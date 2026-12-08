"""The studio's application services: the one API behind the CLI commands.

Like :mod:`shortgen.app`, each function takes plain arguments and returns
plain models, so the CLI stays thin. This module maps the layered shortgen
config (``studio:`` section, project config, environment overrides) onto the
orchestrator's settings and provides the small state operations humans need:
status and explicit approval after an escalation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from shortgen.config import AppConfig, process_environment
from shortgen.errors import ShortgenError
from shortgen.pipeline.workspace import atomic_write_text
from shortgen.studio.contracts import (
    EvaluationReport,
    RunStatus,
    StudioState,
)
from shortgen.studio.orchestrator import (
    ESCALATION_NAME,
    STATE_NAME,
    STUDIO_DIR_NAME,
    StudioOrchestrator,
    StudioSettings,
)

log = logging.getLogger(__name__)


def settings_from_config(config: AppConfig) -> StudioSettings:
    """Map the validated ``studio:`` config section onto orchestrator settings."""
    studio = config.studio
    return StudioSettings(
        style_name=studio.style_name,
        max_rounds=studio.max_rounds,
        score_threshold=studio.score_threshold,
        max_beat_words=studio.max_beat_words,
        target_words=studio.target_words,
        words_per_minute=studio.words_per_minute,
        fact_check_enabled=studio.fact_check_enabled,
        frame_review_enabled=studio.frame_review_enabled,
        require_captions=studio.require_captions,
        max_llm_calls=studio.max_llm_calls,
        aspect=studio.aspect,
        voice=studio.voice,
        styles_dir=studio.styles_dir,
        skeptic_mode=studio.research.skeptic,
        grounding_threshold=studio.research.grounding_threshold,
    )


def run_studio(
    project_dir: Path,
    *,
    topic: str | None = None,
    script_file: Path | None = None,
    config_file: Path | None = None,
    style: str | None = None,
    max_rounds: int | None = None,
    env: dict[str, str] | None = None,
    echo: bool = True,
) -> StudioState:
    """Run (or resume) the full studio lifecycle for one project."""
    environment = env if env is not None else process_environment()
    config = load_config_for(project_dir, config_file, environment)
    settings = settings_from_config(config)
    if style is not None:
        settings.style_name = style
    if max_rounds is not None:
        settings.max_rounds = max_rounds
    project_dir = project_dir.resolve()
    script_text: str | None = None
    if script_file is not None:
        if not script_file.is_file():
            raise ShortgenError(f"script file not found: {script_file}")
        script_text = script_file.read_text(encoding="utf-8")
    if topic is None and script_text is None and not _state_exists(project_dir):
        raise ShortgenError(
            "a new studio project needs --topic or --script; an existing one resumes "
            "with just its directory"
        )
    orchestrator = StudioOrchestrator(
        project_dir,
        settings,
        env=environment,
        llm_config={
            "backend": config.studio.llm.backend,
            "model": config.studio.llm.model,
            "base_url": config.studio.llm.base_url,
        },
        echo=echo,
    )
    return orchestrator.run(topic=topic, script_text=script_text)


def studio_status(project_dir: Path) -> dict[str, Any]:
    """A JSON-friendly snapshot of the studio's state for ``studio status``."""
    state = _load_state_or_fail(project_dir)
    latest_findings: list[dict[str, Any]] = []
    latest_verdict = ""
    latest_score: float | None = None
    if state.latest_evaluation:
        evaluation_path = project_dir / state.latest_evaluation
        if evaluation_path.is_file():
            report = EvaluationReport.model_validate_json(
                evaluation_path.read_text(encoding="utf-8")
            )
            latest_verdict = report.verdict.value
            latest_score = report.overall_score
            latest_findings = [
                {
                    "id": finding.id,
                    "severity": finding.severity.value,
                    "scene_id": finding.scene_id,
                    "dimension": finding.dimension,
                    "reason": finding.reason,
                    "fix": finding.fix_instruction,
                }
                for finding in report.findings
            ]
    return {
        "project_dir": str(project_dir.resolve()),
        "topic": state.topic,
        "style": state.style_name,
        "status": state.status.value,
        "round": state.round,
        "phases": {
            name: {
                "status": record.status.value,
                "attempts": record.attempts,
                "error": record.error,
            }
            for name, record in state.phases.items()
        },
        "latest_verdict": latest_verdict,
        "latest_score": latest_score,
        "findings": latest_findings,
        "budget": {
            "llm_calls": state.budget.llm_calls,
            "input_tokens": state.budget.llm_input_tokens,
            "output_tokens": state.budget.llm_output_tokens,
        },
        "escalation_reason": state.escalation_reason,
        "revision_log": state.revision_log,
    }


def approve_studio(project_dir: Path, note: str = "") -> StudioState:
    """A human's explicit approval after an escalation or a manual fix."""
    state = _load_state_or_fail(project_dir)
    state.status = RunStatus.APPROVED
    state.escalation_reason = None
    if note:
        state.revision_log.append(f"human approval: {note}")
    _save_state(project_dir, state)
    return state


def load_latest_evaluation(project_dir: Path) -> EvaluationReport:
    """The most recent evaluation report, for re-inspection."""
    state = _load_state_or_fail(project_dir)
    if not state.latest_evaluation:
        raise ShortgenError("this project has no evaluation yet")
    path = project_dir / state.latest_evaluation
    if not path.is_file():
        raise ShortgenError(f"the evaluation report is missing: {path}")
    return EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))


def load_config_for(project_dir: Path, config_file: Path | None, env: dict[str, str]) -> AppConfig:
    """shortgen's layered config, applied to this project."""
    from shortgen.config import load_config

    return load_config(
        project_dir=project_dir.resolve() if project_dir.is_dir() else None,
        config_file=config_file,
        env=env,
    )


def _state_exists(project_dir: Path) -> bool:
    return (project_dir / STUDIO_DIR_NAME / STATE_NAME).is_file()


def _load_state_or_fail(project_dir: Path) -> StudioState:
    path = project_dir / STUDIO_DIR_NAME / STATE_NAME
    if not path.is_file():
        raise ShortgenError(
            f"no studio project at {project_dir.resolve()} (missing {path}); "
            "start one with `shortgen studio run --topic ...`"
        )
    return StudioState.model_validate_json(path.read_text(encoding="utf-8"))


def _save_state(project_dir: Path, state: StudioState) -> None:
    from shortgen.studio.contracts import utc_now

    state.updated_at = utc_now()
    atomic_write_text(
        project_dir / STUDIO_DIR_NAME / STATE_NAME, state.model_dump_json(indent=2) + "\n"
    )


def escalation_path(project_dir: Path) -> Path:
    """Where the human-readable escalation report lives."""
    return project_dir / STUDIO_DIR_NAME / ESCALATION_NAME
