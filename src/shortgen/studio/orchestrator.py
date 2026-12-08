"""The Orchestrator: one topic in, one evaluated, approved video out.

It runs the phases in order — research, analysis, story, storyboard, production
(the shortgen pipeline), evaluation — and then loops evaluation and revision
until the evaluator approves, the retry/budget limits are hit, or a human must
decide. Every phase writes its artifact to ``<project>/studio/`` and updates
``state.json`` first, so a restart resumes exactly where the run stopped.

Design rules this module enforces:

- **Approved work is never regenerated.** A revision re-runs production for
  the rejected scene ids only; shortgen's content hashes keep everything
  else untouched even when ``script.md`` is rewritten.
- **The creator never evaluates its own work.** The evaluator is a separate
  object with its own prompts and a mechanical verdict rule.
- **Limits are real.** Evaluation rounds, total LLM calls and wall-clock are
  budgeted; exceeding any of them escalates to a human with a written report
  instead of looping forever or pretending success.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from rich.console import Console

from shortgen import app
from shortgen.console import RichReporter
from shortgen.errors import ShortgenError
from shortgen.pipeline.workspace import Workspace, atomic_write_text
from shortgen.studio.analysis import AnalysisAgent
from shortgen.studio.contracts import (
    AssignedAgent,
    EvaluationReport,
    Finding,
    PhaseName,
    PhaseStatus,
    ResearchDossier,
    RunStatus,
    ScriptDocument,
    Severity,
    StoryBlueprint,
    Storyboard,
    StudioState,
    TargetKind,
    Verdict,
)
from shortgen.studio.evaluator import EvaluationConfig, Evaluator
from shortgen.studio.events import EventLog, StudioReporter, save_artifact
from shortgen.studio.llm import LLMClient, LLMResponse, select_client
from shortgen.studio.research import ResearchAgent, SearchBackend, default_backends
from shortgen.studio.revision import RevisionAgent, RevisionPlan
from shortgen.studio.story import StoryAgent
from shortgen.studio.storyboard import StoryboardAgent
from shortgen.studio.style_dna import StyleProfile, StyleStore

log = logging.getLogger(__name__)

STUDIO_DIR_NAME = "studio"
STATE_NAME = "state.json"
ARTIFACTS_DIR = "artifacts"
EVALUATIONS_DIR = "evaluations"
ESCALATION_NAME = "ESCALATION.md"


class StudioBudgetError(ShortgenError):
    """A budget limit was reached; the run must stop and escalate."""


@dataclass
class StudioSettings:
    """Everything the orchestrator needs beyond shortgen's own config.

    Defaults are deliberately minimal: they describe *structure* (how many
    rounds, how long a beat may be) and never how the video should look.
    The look comes from the user's Style DNA profile or shortgen's defaults.
    """

    style_name: str = ""
    max_rounds: int = 3
    score_threshold: float = 75.0
    max_beat_words: int = 40
    target_words: int = 140
    words_per_minute: int = 150
    fact_check_enabled: bool = True
    frame_review_enabled: bool = True
    require_captions: bool = True
    max_llm_calls: int = 250
    max_research_sources: int = 6
    skeptic_mode: str = "lexical"
    grounding_threshold: float = 0.55
    aspect: str = "9:16"
    voice: str = ""  # empty = shortgen's configured default
    styles_dir: str = "styles"  # where Style DNA profiles live


@dataclass
class StudioRun:
    """The assembled agents for one run, sharing one LLM budget."""

    project_dir: Path
    settings: StudioSettings
    llm: LLMClient
    reporter: StudioReporter
    state: StudioState
    event_log: EventLog
    studio_dir: Path
    artifacts_dir: Path
    evaluations_dir: Path
    research_backends: list[SearchBackend] = field(default_factory=list)
    research: ResearchAgent = field(init=False)
    analysis: AnalysisAgent = field(init=False)
    story: StoryAgent = field(init=False)
    storyboard: StoryboardAgent = field(init=False)
    evaluator: Evaluator = field(init=False)
    revision: RevisionAgent = field(init=False)
    styles: StyleStore = field(init=False)
    profile: StyleProfile | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.research = ResearchAgent(
            llm=self.llm,
            backends=self.research_backends,
            reporter=self.reporter,
            max_sources=self.settings.max_research_sources,
            skeptic_mode=self.settings.skeptic_mode,
            grounding_threshold=self.settings.grounding_threshold,
        )
        self.analysis = AnalysisAgent(self.llm, self.reporter)
        self.story = StoryAgent(self.llm, self.reporter, self.settings.max_beat_words)
        self.storyboard = StoryboardAgent(self.llm, self.reporter)
        self.evaluator = Evaluator(
            llm=self.llm,
            config=EvaluationConfig(
                score_threshold=self.settings.score_threshold,
                fact_check_enabled=self.settings.fact_check_enabled,
                frame_review_enabled=self.settings.frame_review_enabled,
                require_captions=self.settings.require_captions,
            ),
            reporter=self.reporter,
            event_log=self.event_log,
        )
        self.revision = RevisionAgent(self.reporter)
        self.styles = StyleStore(self.styles_dir())
        if self.settings.style_name:
            self.profile = self.styles.load(self.settings.style_name)

    def styles_dir(self) -> Path:
        """Where style profiles live; relative to the working directory like ``projects``."""
        return Path(self.settings.styles_dir).expanduser().resolve()

    def style_block(self) -> str:
        """The style DNA as prompt text; empty until the user provides one."""
        if self.profile is None:
            return ""
        return self.profile.prompt_block()


def make_usage_tracker(run: StudioRun) -> None:
    """Wire the shared budget counter into the run's LLM client."""

    def track(agent: str, purpose: str, response: LLMResponse) -> None:
        run.state.budget.llm_calls += 1
        run.state.budget.llm_input_tokens += response.input_tokens
        run.state.budget.llm_output_tokens += response.output_tokens
        run.event_log.llm_call(
            agent, purpose, response.latency_s, response.input_tokens, response.output_tokens
        )
        if run.state.budget.llm_calls > run.settings.max_llm_calls:
            raise StudioBudgetError(
                f"the run exceeded its budget of {run.settings.max_llm_calls} LLM calls"
            )

    run.llm.set_usage_callback(track)


class StudioOrchestrator:
    """Builds a run from config and drives it to a terminal state."""

    def __init__(
        self,
        project_dir: Path,
        settings: StudioSettings,
        env: dict[str, str] | None = None,
        llm_config: dict[str, Any] | None = None,
        echo: bool = True,
        llm: LLMClient | None = None,
        backends: list[SearchBackend] | None = None,
    ) -> None:
        self.project_dir = project_dir.resolve()
        self.settings = settings
        self._env = env or {}
        self._llm_config = llm_config or {}
        self._echo = echo
        self._llm_override = llm  # test seam: a prepared client replaces the built one
        self._backends_override = backends

    def _research_backends(self) -> list[SearchBackend]:
        """The test's stub backends when given, else the environment's real ones."""
        if self._backends_override is not None:
            return self._backends_override
        from shortgen.config import process_environment

        return default_backends(process_environment())

    def run(self, topic: str | None = None, script_text: str | None = None) -> StudioState:
        """Execute the full lifecycle, resuming an interrupted run when there is one."""
        reporter = StudioReporter(echo=self._echo)
        studio_dir = self.project_dir / STUDIO_DIR_NAME
        run = StudioRun(
            project_dir=self.project_dir,
            settings=self.settings,
            llm=self._build_llm(reporter),
            reporter=reporter,
            state=self._load_or_init_state(topic, script_text),
            event_log=EventLog(studio_dir),
            studio_dir=studio_dir,
            artifacts_dir=studio_dir / ARTIFACTS_DIR,
            evaluations_dir=studio_dir / EVALUATIONS_DIR,
            research_backends=self._research_backends(),
        )
        for backend in run.research.backends:
            backend.set_log(run.event_log)
        make_usage_tracker(run)
        state = run.state
        try:
            if state.status is RunStatus.APPROVED:
                reporter.phase("studio", "this project is already approved; nothing to do")
                return state
            reporter.phase(
                "studio",
                f"project {self.project_dir.name}: topic={state.topic or '(script)'} "
                f"style={state.style_name or '(default)'}",
            )
            dossier, blueprint, document, storyboard = self._creative_chain(run)
            self._prepare_project(run, document, storyboard)
            self._produce(run, reporter)
            self._evaluate_loop(run, dossier, blueprint, document, storyboard)
        except StudioBudgetError as exc:
            self._escalate(run, f"budget exhausted: {exc}")
        except KeyboardInterrupt:
            state.updated_at = _now()
            self._save_state(run)
            reporter.phase("studio", "interrupted; run the same command to resume")
            raise
        except (ShortgenError, RuntimeError, ValueError, OSError) as exc:
            state.status = RunStatus.FAILED
            state.escalation_reason = str(exc)
            self._save_state(run)
            reporter.phase("studio", f"FAILED: {exc}")
            log.exception("studio run failed")
        return state

    # --- creative chain -------------------------------------------------------

    def _creative_chain(
        self, run: StudioRun
    ) -> tuple[ResearchDossier, StoryBlueprint, ScriptDocument, Storyboard]:
        """Research -> analysis -> story -> storyboard, skipping completed phases."""
        reporter = run.reporter
        run.reporter.phase(PhaseName.RESEARCH.value, "gathering sources and facts")
        dossier = self._phase(run, PhaseName.RESEARCH, self._run_research)
        run.reporter.phase(PhaseName.ANALYSIS.value, "designing the story blueprint")
        blueprint = self._phase(
            run, PhaseName.ANALYSIS, lambda: run.analysis.analyze(dossier, run.style_block())
        )
        run.reporter.phase(PhaseName.STORY.value, "writing the script")
        document = self._phase(
            run, PhaseName.STORY, lambda: run.story.write(blueprint, dossier, run.style_block())
        )
        run.reporter.phase(PhaseName.STORYBOARD.value, "planning the scenes")
        storyboard = self._phase(
            run,
            PhaseName.STORYBOARD,
            lambda: run.storyboard.plan(document, blueprint, run.style_block()),
        )
        reporter.detail("studio", f"{len(storyboard.scenes)} scenes ready for production")
        return dossier, blueprint, document, storyboard

    def _run_research(self, run: StudioRun) -> ResearchDossier:
        """Topic mode researches; script mode verifies the script's own claims."""
        state = run.state
        if state.topic:
            return run.research.research(state.topic)
        script_text = self._script_text(run)
        return run.research.verify_script(script_text)

    def _script_text(self, run: StudioRun) -> str:
        script_path = Workspace(run.project_dir).script_path
        if script_path.is_file():
            return script_path.read_text(encoding="utf-8")
        raise ShortgenError("no script.md in the project; give --topic or a script file")

    # --- production -----------------------------------------------------------

    def _prepare_project(
        self, run: StudioRun, document: ScriptDocument, storyboard: Storyboard
    ) -> None:
        """Write ``script.md`` (with visual directions) and ``config.yaml``."""
        script_md = render_script_md(document, storyboard)
        atomic_write_text(Workspace(run.project_dir).script_path, script_md)
        config_yaml = render_project_config(run.settings, run.profile)
        atomic_write_text(run.project_dir / "config.yaml", config_yaml)
        if not (run.project_dir / "manifest.json").is_file():
            app.init_project(run.project_dir)
        run.state.phase(PhaseName.PRODUCTION).status = PhaseStatus.PENDING
        self._save_state(run)

    def _produce(
        self,
        run: StudioRun,
        reporter: StudioReporter,
        scene_ids: list[str] | None = None,
        force: bool = False,
    ) -> None:
        """Run the shortgen pipeline (plan, speech, image, video, subtitles, render).

        With ``scene_ids`` the per-scene stages regenerate only those scenes;
        assembly stages (compose, render) always run so the final video is
        rebuilt. With ``force`` the selected units redo even if fresh.
        """
        phase = run.state.phase(PhaseName.PRODUCTION)
        phase.status = PhaseStatus.RUNNING
        phase.attempts += 1
        phase.started_at = _now()
        run.event_log.phase_started("production", f"scenes={scene_ids or 'all'} force={force}")
        self._save_state(run)
        started = time.monotonic()
        try:
            summary = app.execute(
                run.project_dir,
                None,
                force=force,
                scene_ids=scene_ids,
                env=self._env or None,
                reporter=RichReporter(Console(stderr=True)),
            )
            for stage in summary.stages:
                reporter.detail(
                    "production",
                    f"{stage.stage}: {stage.completed} done, {stage.skipped} skipped, "
                    f"{len(stage.failed)} failed",
                )
                if stage.failed:
                    raise RuntimeError(
                        f"production failed at stage '{stage.stage}' for: {', '.join(stage.failed)}"
                    )
            if summary.final_video is None:
                raise RuntimeError("production completed but produced no final video")
        except Exception as exc:
            # Record the real failure in the phase and the state; never pretend.
            phase.status = PhaseStatus.FAILED
            phase.error = str(exc)
            phase.finished_at = _now()
            run.event_log.phase_finished("production", "failed", str(exc))
            self._save_state(run)
            raise
        phase.status = PhaseStatus.DONE
        phase.error = None
        phase.finished_at = _now()
        run.event_log.phase_finished(
            "production", "done", f"{time.monotonic() - started:.0f}s -> {summary.final_video}"
        )
        self._save_state(run)
        reporter.phase("production", f"video built: {summary.final_video}")

    # --- evaluation and revision ---------------------------------------------

    def _evaluate_loop(
        self,
        run: StudioRun,
        dossier: ResearchDossier,
        blueprint: StoryBlueprint,
        document: ScriptDocument,
        storyboard: Storyboard,
    ) -> None:
        """Evaluate, revise, re-produce, re-evaluate — until approved or exhausted."""
        while True:
            run.state.round += 1
            round_number = run.state.round
            run.reporter.phase("evaluation", f"round {round_number}: judging the work")
            report = run.evaluator.evaluate(
                run.project_dir,
                dossier,
                blueprint,
                document,
                storyboard,
                round_number,
                run.style_block(),
            )
            path = save_artifact(run.evaluations_dir, f"round-{round_number}.json", report)
            run.state.latest_evaluation = str(path.relative_to(run.project_dir))
            run.state.evaluation_history.append(run.state.latest_evaluation)
            run.reporter.detail(
                "evaluation",
                f"score {report.overall_score:.0f}, verdict {report.verdict.value}, "
                f"{len(report.findings)} finding(s)",
            )
            if report.verdict is Verdict.APPROVE:
                run.state.status = RunStatus.APPROVED
                self._save_state(run)
                run.reporter.phase("studio", f"APPROVED after {round_number} round(s)")
                return
            completed_rejections = len(
                [path for path in run.state.evaluation_history if "round-" in path]
            )
            if completed_rejections >= self.settings.max_rounds:
                self._escalate(
                    run,
                    f"round {round_number} is rejected: {completed_rejections} completed "
                    f"evaluation round(s) did not pass and "
                    f"{len(report.critical_findings)} critical finding(s) remain",
                )
                return
            run.state.phase(PhaseName.REVISION).status = PhaseStatus.RUNNING
            self._save_state(run)
            plan = run.revision.route(
                report,
                rejected_scenes=self._scenes_flagged_on_video(report),
            )
            if not plan.directives:
                self._escalate(
                    run, "the evaluator rejected the work but produced no repairable findings"
                )
                return
            if plan.escalate:
                self._escalate(run, plan.escalation_reason)
                return
            document, storyboard, dossier, blueprint = self._apply_plan(
                run, plan, document, storyboard, dossier, blueprint, report
            )
            if plan.regenerate_scene_ids:
                self._produce(
                    run,
                    run.reporter,
                    scene_ids=plan.regenerate_scene_ids,
                    force=True,
                )
            elif not plan.rerendered:
                raise ShortgenError(
                    "the revision plan contains no rebuildable work: "
                    + ", ".join(d.action for d in plan.directives)
                )
            run.state.phase(PhaseName.REVISION).status = PhaseStatus.DONE
            run.state.revision_log.append(
                f"round-{round_number}: {', '.join(d.action for d in plan.directives)}"
            )
            self._save_state(run)

    def _apply_plan(
        self,
        run: StudioRun,
        plan: RevisionPlan,
        document: ScriptDocument,
        storyboard: Storyboard,
        dossier: ResearchDossier,
        blueprint: StoryBlueprint,
        report: EvaluationReport,
    ) -> tuple[ScriptDocument, Storyboard, ResearchDossier, StoryBlueprint]:
        """Execute the revision plan against the current artifacts."""
        findings = report.findings
        rerendered = False
        rewritten_scene_ids: list[str] = []
        for directive in plan.directives:
            run.event_log.revision(
                directive.round,
                directive.assigned_agent.value,
                directive.action,
                directive.scene_ids,
            )
            if directive.action == "rewrite_beats":
                document, affected = self._rewrite_beats(
                    run, document, storyboard, findings, dossier
                )
                rewritten_scene_ids.extend(affected)
            elif directive.action == "restoryboard_scene":
                storyboard = self._restoryboard(run, document, storyboard, findings)
            elif directive.action == "re_research":
                dossier = run.research.research(
                    run.state.topic or "the topic",
                    corrective="; ".join(f.reason for f in findings[:3]),
                )
                blueprint = run.analysis.analyze(dossier, run.style_block())
                document = run.story.write(blueprint, dossier, run.style_block())
                storyboard = run.storyboard.plan(document, blueprint, run.style_block())
            elif directive.action == "rerender_project":
                # Assembly only: subtitles, compose, render, forced. Cheap and safe.
                from shortgen.pipeline.catalog import RENDER_STAGES

                app.execute(
                    run.project_dir,
                    RENDER_STAGES,
                    force=True,
                    env=self._env or None,
                    reporter=RichReporter(Console(stderr=True)),
                )
                rerendered = True
            elif directive.action == "escalate":
                raise ShortgenError(directive.instructions)
        if rewritten_scene_ids:
            # Rewritten narration must be re-illustrated: the storyboard carries
            # each beat's narration verbatim, so those scenes get new visuals.
            storyboard = self._replan_after_rewrite(
                run, document, storyboard, findings, rewritten_scene_ids
            )
        self._prepare_project(run, document, storyboard)
        # The artifacts must match what production just used, so a restart
        # resumes from the revised versions, not the originals.
        save_artifact(run.artifacts_dir, "story.json", document)
        save_artifact(run.artifacts_dir, "storyboard.json", storyboard)
        save_artifact(run.artifacts_dir, "analysis.json", blueprint)
        save_artifact(run.artifacts_dir, "research.json", dossier)
        plan.rerendered = rerendered
        return document, storyboard, dossier, blueprint

    def _rewrite_beats(
        self,
        run: StudioRun,
        document: ScriptDocument,
        storyboard: Storyboard,
        findings: list[Finding],
        dossier: ResearchDossier,
    ) -> tuple[ScriptDocument, list[str]]:
        """Replace the rejected beats with the story agent's rewrite.

        Returns the updated document and the scene ids whose narration
        changed, so their visuals get re-planned too.
        """
        story_findings = [f for f in findings if f.assigned_agent is AssignedAgent.STORY]
        if not story_findings:
            return document, []
        replacement = run.story.revise_beats(document, story_findings, dossier)
        by_id = {beat.id: beat for beat in document.beats}
        changed_ids: list[str] = []
        for beat in replacement:
            old = by_id.get(beat.id)
            by_id[beat.id] = beat
            if old is not None and old.narration.strip() != beat.narration.strip():
                changed_ids.append(f"s{beat.id[1:]}")
        beats = [by_id[f"b{index + 1:03d}"] for index in range(len(document.beats))]
        return document.model_copy(update={"beats": beats}), changed_ids

    def _replan_after_rewrite(
        self,
        run: StudioRun,
        document: ScriptDocument,
        storyboard: Storyboard,
        findings: list[Finding],
        scene_ids: list[str],
    ) -> Storyboard:
        """Re-plan the visuals of scenes whose narration was rewritten."""
        narration_map = {
            scene.scene_id: _beat_narration(document, scene.beat_id)
            for scene in storyboard.scenes
            if scene.scene_id in scene_ids
        }
        synthetic = [
            Finding(
                id=f"rewrite-{scene_id}",
                severity=Severity.MAJOR,
                target_kind=TargetKind.STORYBOARD,
                scene_id=scene_id,
                dimension="narration_change",
                reason="the narration of this scene was rewritten",
                evidence="",
                fix_instruction="re-plan the visual to match the new narration",
                assigned_agent=AssignedAgent.STORYBOARD,
            )
            for scene_id in scene_ids
        ]
        replacement = run.storyboard.revise_scene(storyboard, synthetic, narration_map)
        by_id = {scene.scene_id: scene for scene in storyboard.scenes}
        for scene in replacement:
            by_id[scene.scene_id] = scene
        scenes = [by_id[f"s{index + 1:03d}"] for index in range(len(storyboard.scenes))]
        return storyboard.model_copy(update={"scenes": scenes})

    def _restoryboard(
        self,
        run: StudioRun,
        document: ScriptDocument,
        storyboard: Storyboard,
        findings: list[Finding],
    ) -> Storyboard:
        """Re-plan the rejected scenes against their (possibly rewritten) narration."""
        storyboard_findings = [f for f in findings if f.assigned_agent is AssignedAgent.STORYBOARD]
        if not storyboard_findings:
            return storyboard
        narration_map = {
            scene.scene_id: _beat_narration(document, scene.beat_id)
            for scene in storyboard.scenes
            if scene.scene_id in {f.scene_id for f in storyboard_findings if f.scene_id}
        }
        replacement = run.storyboard.revise_scene(storyboard, storyboard_findings, narration_map)
        by_id = {scene.scene_id: scene for scene in storyboard.scenes}
        for scene in replacement:
            by_id[scene.scene_id] = scene
        scenes = [by_id[f"s{index + 1:03d}"] for index in range(len(storyboard.scenes))]
        return storyboard.model_copy(update={"scenes": scenes})

    # --- state ----------------------------------------------------------------

    def _load_or_init_state(self, topic: str | None, script_text: str | None) -> StudioState:
        """Fresh state for a new project, or the saved one for a resumed run."""
        state_path = self.project_dir / STUDIO_DIR_NAME / STATE_NAME
        if state_path.is_file():
            import json

            data = json.loads(state_path.read_text(encoding="utf-8"))
            state = StudioState.model_validate(data)
            if state.status is RunStatus.RUNNING:
                return state
            if state.status in {RunStatus.NEEDS_HUMAN, RunStatus.FAILED}:
                state.status = RunStatus.RUNNING
                state.escalation_reason = None
                return state
            return state
        if script_text is not None:
            Workspace(self.project_dir).script_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(Workspace(self.project_dir).script_path, script_text)
        return StudioState(
            project_dir=str(self.project_dir),
            topic=topic,
            style_name=self.settings.style_name,
        )

    def _save_state(self, run: StudioRun) -> None:
        run.state.updated_at = _now()
        atomic_write_text(
            run.project_dir / STUDIO_DIR_NAME / STATE_NAME,
            run.state.model_dump_json(indent=2) + "\n",
        )

    def _phase(self, run: StudioRun, name: PhaseName, work: Callable[..., Any]) -> Any:
        """Run one creative phase with resume support and artifact persistence."""
        record = run.state.phase(name)
        if record.status is PhaseStatus.DONE and record.artifact:
            path = run.project_dir / record.artifact
            if path.is_file():
                run.reporter.detail(name, "already done; reusing the saved artifact")
                return _load_artifact(path)
            record.status = PhaseStatus.PENDING
        record.status = PhaseStatus.RUNNING
        record.attempts += 1
        record.started_at = _now()
        run.event_log.phase_started(name.value)
        self._save_state(run)
        try:
            result = work(run) if _takes_run(work) else work()
        except Exception as exc:
            record.status = PhaseStatus.FAILED
            record.error = str(exc)
            run.event_log.phase_finished(name.value, "failed", str(exc))
            self._save_state(run)
            raise
        record.status = PhaseStatus.DONE
        record.error = None  # an earlier failed attempt must not shadow the success
        record.finished_at = _now()
        record.artifact = str(
            save_artifact(run.artifacts_dir, f"{name.value}.json", result).relative_to(
                run.project_dir
            )
        )
        run.event_log.phase_finished(name.value, "done")
        self._save_state(run)
        return result

    def _build_llm(self, reporter: StudioReporter) -> LLMClient:
        if self._llm_override is not None:
            return self._llm_override
        from shortgen.config import process_environment

        env = self._env or process_environment()
        try:
            client = select_client(env, self._llm_config)
            reporter.agent("studio", f"LLM: {client.health()}")
        except Exception as exc:
            raise ShortgenError(f"the studio's LLM is not usable: {exc}") from exc
        return client

    def _scenes_flagged_on_video(self, report: EvaluationReport) -> set[str]:
        """Scene ids whose *rendered* output was flagged (image/clip/frame findings)."""
        flagged: set[str] = set()
        for finding in report.findings:
            if finding.scene_id is None or not _routable(finding.scene_id):
                continue
            if finding.target_kind in {
                TargetKind.SCENE_IMAGE,
                TargetKind.SCENE_CLIP,
                TargetKind.FINAL_VIDEO,
            }:
                flagged.add(finding.scene_id)
        return flagged

    def _escalate(self, run: StudioRun, reason: str) -> None:
        """Stop honestly: write the escalation report and mark the run for a human."""
        run.state.status = RunStatus.NEEDS_HUMAN
        run.state.escalation_reason = reason
        self._save_state(run)
        escalation = run.project_dir / STUDIO_DIR_NAME / ESCALATION_NAME
        latest = run.state.latest_evaluation
        lines = [
            "# Escalation: the studio needs a human decision",
            "",
            f"**Reason:** {reason}",
            "",
            f"**Latest evaluation:** {latest or '(none)'}, round {run.state.round}",
            "",
            "## What to do",
            "",
            "- Inspect the evaluation JSON and the artifacts under `studio/artifacts/`.",
            "- Fix the cause (edit `script.md`, the style profile, or the config), then run "
            "`shortgen studio run " + str(self.project_dir) + "` again to resume.",
            "- If the work is good enough for you, approve it explicitly: "
            "`shortgen studio approve " + str(self.project_dir) + "`.",
        ]
        atomic_write_text(escalation, "\n".join(lines) + "\n")
        run.event_log.emit("escalation", reason=reason)
        run.reporter.phase("studio", f"NEEDS HUMAN: {reason} (see {escalation})")


def _routable(scene_id: str | None) -> bool:
    """Whether a finding's scene id names a real scene (sNNN) or is model noise."""
    return scene_id is not None and scene_id.startswith("s") and scene_id[1:].isdigit()


def _takes_run(work: Callable[..., Any]) -> bool:
    """Whether a phase function wants the run object as its argument."""
    import inspect

    parameters = inspect.signature(work).parameters
    return bool(parameters)


def _load_artifact(path: Path) -> Any:
    """Load a saved phase artifact back into its model, by module convention."""
    import json

    from shortgen.studio.contracts import ResearchDossier, ScriptDocument, StoryBlueprint
    from shortgen.studio.contracts import Storyboard as StoryboardModel

    data = json.loads(path.read_text(encoding="utf-8"))
    for model in (ResearchDossier, StoryBlueprint, ScriptDocument, StoryboardModel):
        try:
            return model.model_validate(data)
        except ValidationError as exc:  # the next contract may match
            log.debug("artifact %s is not a %s: %s", path.name, model.__name__, exc)
            continue
    raise ShortgenError(f"cannot interpret the saved artifact {path}")


def _beat_narration(document: ScriptDocument, beat_id: str) -> str:
    for beat in document.beats:
        if beat.id == beat_id:
            return beat.narration
    raise ShortgenError(f"beat {beat_id} does not exist in the script")


def render_script_md(document: ScriptDocument, storyboard: Storyboard) -> str:
    """The shortgen-native script: one paragraph per scene, directions as comments.

    Paragraph breaks are scene breaks in shortgen's planner, and each beat is
    capped at the configured word count, so the mapping stays one-to-one.
    """
    lines = [f"# {document.title}", ""]
    for scene in storyboard.scenes:
        lines.append(scene.narration)
        lines.append(f"<!-- image: {scene.image_prompt} -->")
        if scene.motion_prompt:
            lines.append(f"<!-- motion: {scene.motion_prompt} -->")
        lines.append(f"<!-- camera: {scene.camera.value} -->")
        if scene.negative_prompt:
            lines.append(f"<!-- negative: {scene.negative_prompt} -->")
        lines.append("")
    return "\n".join(lines)


def render_project_config(settings: StudioSettings, profile: StyleProfile | None) -> str:
    """The project's ``config.yaml``: only what the studio decides, nothing invented."""
    lines = [
        "# Written by the studio orchestrator. Edit style DNA via `shortgen studio style`.",
        "project:",
        f"  aspect: '{settings.aspect}'",
    ]
    if profile is not None and profile.visual.style:
        lines.append(f"  style: {yaml_quote(profile.visual.style)}")
    if profile is not None and profile.visual.grading:
        lines.append(f"  # grading: {profile.visual.grading}")
    lines += [
        "planning:",
        f"  max_scene_words: {settings.max_beat_words}",
        f"  words_per_minute: {settings.words_per_minute}",
    ]
    if profile is not None and profile.audio.voice:
        lines += ["speech:", f"  voice: {yaml_quote(profile.audio.voice)}"]
    elif settings.voice:
        lines += ["speech:", f"  voice: {yaml_quote(settings.voice)}"]
    if profile is not None and profile.captions.uppercase is not None:
        lines += [
            "subtitles:",
            "  enabled: true",
            "  style:",
            f"    uppercase: {str(profile.captions.uppercase).lower()}",
        ]
    return "\n".join(lines) + "\n"


def yaml_quote(text: str) -> str:
    """A safe double-quoted YAML scalar."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{escaped}"'


def _now() -> datetime:
    from shortgen.studio.contracts import utc_now

    return utc_now()
