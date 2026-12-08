"""The studio's data contracts: what they enforce without any model running."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from shortgen.studio.contracts import (
    AssignedAgent,
    Claim,
    EvaluationReport,
    Finding,
    ResearchDossier,
    Severity,
    TargetKind,
    Verdict,
)

WIKI = "https://en.wikipedia.org/wiki/Moonlight_Lighthouse"


def test_a_claim_without_sources_cannot_exist() -> None:
    with pytest.raises(ValidationError, match="no sources"):
        Claim(id="c000", text="something true", source_urls=[])


def test_a_claim_with_sources_is_valid() -> None:
    claim = Claim(id="c000", text="built in 1853", source_urls=[WIKI])
    assert claim.source_urls == [WIKI]


def test_a_dossier_round_trips_through_json() -> None:
    dossier = ResearchDossier(
        topic="t",
        claims=[Claim(id="c000", text="built in 1853", source_urls=[WIKI])],
    )
    restored = ResearchDossier.model_validate_json(dossier.model_dump_json())
    assert restored.claims[0].text == "built in 1853"


def _finding(severity: Severity) -> Finding:
    return Finding(
        id="f1-00",
        severity=severity,
        target_kind=TargetKind.SCRIPT,
        scene_id="s002",
        dimension="factual_accuracy",
        reason="invented date",
        fix_instruction="rewrite the beat",
        assigned_agent=AssignedAgent.STORY,
    )


def test_one_critical_finding_is_reported_as_blocking() -> None:
    report = EvaluationReport(
        round=1,
        subject="round deliverable",
        overall_score=95.0,
        verdict=Verdict.REJECT,
        findings=[_finding(Severity.MINOR), _finding(Severity.CRITICAL)],
    )
    assert [finding.id for finding in report.critical_findings] == ["f1-00"]


def test_a_high_score_with_no_findings_can_approve() -> None:
    report = EvaluationReport(
        round=1,
        subject="round deliverable",
        overall_score=92.0,
        verdict=Verdict.APPROVE,
    )
    assert report.critical_findings == []
    assert report.verdict is Verdict.APPROVE
