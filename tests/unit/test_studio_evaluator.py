"""The Evaluator's verdict mechanics: the score can never rescue a critical error."""

from __future__ import annotations

from shortgen.domain.subtitles import Cue
from shortgen.studio.contracts import AssignedAgent, Finding, Severity, TargetKind, Verdict
from shortgen.studio.evaluator import EvaluationConfig, Evaluator


def finding(severity: Severity) -> Finding:
    return Finding(
        id="f1-00",
        severity=severity,
        target_kind=TargetKind.SCRIPT,
        dimension="factual_accuracy",
        reason="invented",
        fix_instruction="fix",
        assigned_agent=AssignedAgent.STORY,
    )


def test_scores_subtract_by_severity() -> None:
    evaluator = Evaluator(llm=None)  # the verdict rules are pure; no model needed
    assert evaluator._score([finding(Severity.MINOR)]) == 96.0
    assert evaluator._score([finding(Severity.MAJOR)]) == 88.0
    assert evaluator._score([finding(Severity.CRITICAL)]) == 60.0
    assert evaluator._score([finding(Severity.CRITICAL)] * 4) == 0.0


def test_a_critical_finding_rejects_no_matter_what_the_score_says() -> None:
    evaluator = Evaluator(llm=None)
    assert evaluator._verdict([finding(Severity.CRITICAL)], score=95.0) is Verdict.REJECT


def test_a_score_below_the_threshold_rejects_without_critical_findings() -> None:
    evaluator = Evaluator(llm=None, config=EvaluationConfig(score_threshold=75.0))
    majors = [finding(Severity.MAJOR)] * 3  # 100 - 36 = 64
    assert evaluator._verdict(majors, score=evaluator._score(majors)) is Verdict.REJECT


def test_a_clean_high_score_approves() -> None:
    evaluator = Evaluator(llm=None, config=EvaluationConfig(score_threshold=75.0))
    assert evaluator._verdict([], score=100.0) is Verdict.APPROVE


def test_a_higher_threshold_raises_the_bar() -> None:
    evaluator = Evaluator(llm=None, config=EvaluationConfig(score_threshold=90.0))
    three_minors = [finding(Severity.MINOR)] * 3  # 88, below the higher bar
    assert evaluator._verdict(three_minors, score=evaluator._score(three_minors)) is Verdict.REJECT
    two_minors = [finding(Severity.MINOR)] * 2  # 92, above the higher bar
    assert evaluator._verdict(two_minors, score=evaluator._score(two_minors)) is Verdict.APPROVE


def test_caption_coverage_measures_the_narrated_timeline() -> None:
    evaluator = Evaluator(llm=None)
    cues = [
        Cue(start=0.0, end=2.0, lines=["a"]),
        Cue(start=2.5, end=4.5, lines=["b"]),
    ]
    assert evaluator._caption_coverage(cues, total_s=5.0) == 0.8
    assert evaluator._caption_coverage(cues, total_s=0.0) == 0.0
    assert evaluator._caption_coverage([], total_s=10.0) == 0.0


def test_scene_id_derivation_from_beats() -> None:
    from shortgen.studio.evaluator import _scene_for

    assert _scene_for("b003") == "s003"
    assert _scene_for("s003") is None
    assert _scene_for("nonsense") is None
