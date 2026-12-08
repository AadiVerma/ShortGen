"""Observability: a JSONL event log every agent writes to, plus a console reporter.

Every phase start/finish, every LLM call (with latency and token counts),
every search, every finding and every verdict lands in
``<project>/studio/events.jsonl`` as one JSON object per line, so the whole
run can be replayed or tailed while it happens:

    tail -f <project>/studio/events.jsonl | python3 -m json.tool
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from rich.console import Console

from shortgen.pipeline.workspace import atomic_write_text

EVENTS_NAME = "events.jsonl"

log = logging.getLogger(__name__)


class StudioReporter:
    """Console visibility into what the studio is doing right now."""

    def __init__(self, echo: bool = True, console: Console | None = None) -> None:
        self._echo = echo
        self._console = console or Console(highlight=False)

    def phase(self, phase: str, message: str) -> None:
        """A phase-level milestone."""
        if self._echo:
            self._console.print(f"\n[bold cyan]=== [{phase}][/bold cyan] {message}", soft_wrap=True)
        log.info("[%s] %s", phase, message)

    def agent(self, agent: str, message: str) -> None:
        """An agent-level step."""
        if self._echo:
            self._console.print(f"  [bold] [{agent}][/bold] {message}", soft_wrap=True)
        log.info("[%s] %s", agent, message)

    def detail(self, agent: str, message: str) -> None:
        """Fine-grained progress inside an agent."""
        if self._echo:
            self._console.print(f"    [dim]{agent}:[/dim] {message}", soft_wrap=True)
        log.debug("[%s] %s", agent, message)


class EventLog:
    """Append-only JSONL log of everything the studio does."""

    def __init__(self, studio_dir: Path) -> None:
        self._path = studio_dir / EVENTS_NAME
        studio_dir.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields: Any) -> None:
        """Append one event; never raises on logging failure."""
        record = {"at": datetime.now(UTC).isoformat(timespec="milliseconds"), "event": event}
        record.update(fields)
        try:
            line = json.dumps(record, default=str, ensure_ascii=False)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            log.warning("could not append to the event log %s", self._path)

    def phase_started(self, phase: str, detail: str = "") -> None:
        self.emit("phase_started", phase=phase, detail=detail)

    def phase_finished(self, phase: str, status: str, detail: str = "") -> None:
        self.emit("phase_finished", phase=phase, status=status, detail=detail)

    def llm_call(
        self, agent: str, purpose: str, latency_s: float, input_tokens: int, output_tokens: int
    ) -> None:
        self.emit(
            "llm_call",
            agent=agent,
            purpose=purpose,
            latency_s=round(latency_s, 3),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def search_call(self, backend: str, query: str, results: int) -> None:
        self.emit("search_call", backend=backend, query=query, results=results)

    def finding(self, severity: str, target: str, scene_id: str | None, reason: str) -> None:
        self.emit(
            "finding", severity=severity, target_kind=target, scene_id=scene_id, reason=reason
        )

    def verdict(self, round_number: int, verdict: str, score: float, findings: int) -> None:
        self.emit(
            "verdict", round=round_number, verdict=verdict, score=score, finding_count=findings
        )

    def revision(self, round_number: int, agent: str, action: str, scenes: list[str]) -> None:
        self.emit("revision", round=round_number, agent=agent, action=action, scene_ids=scenes)


def save_artifact(studio_dir: Path, name: str, model: BaseModel) -> Path:
    """Write one agent's structured output as pretty JSON and return its path."""
    path = studio_dir / name
    atomic_write_text(path, model.model_dump_json(indent=2) + "\n")
    return path
