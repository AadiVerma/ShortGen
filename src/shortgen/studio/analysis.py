"""The Analysis Agent: turn research into a story blueprint.

It decides what the story is *about* before anyone writes a line: the angle
within the topic, the central conflict, why a viewer should care, the beat
structure, and which research claims carry the load. It also writes down
honestly what the research could not establish, so the story agent knows the
edges of the truth it may tell.
"""

from __future__ import annotations

import json

from shortgen.studio.contracts import ResearchDossier, StoryBlueprint
from shortgen.studio.events import StudioReporter
from shortgen.studio.llm import LLMClient

ANALYSIS_SYSTEM = (
    "You are a story analyst for short-form documentary videos. You receive research "
    "(claims with sources, timeline, conflicts, open questions) about a topic. Choose the "
    "single most compelling TRUE story inside it: a specific angle with a central conflict, "
    "real stakes and a clear arc. Then design 4-8 beats ('hook', 'setup', 'rising', 'turn', "
    "'climax', 'resolution', ...) each with a goal, the emotion it should produce, and the "
    "claim ids it relies on. Be bold with the angle but absolutely strict with the facts: "
    "only use claims that exist. If the research is too thin for the angle you want, say so "
    "in 'warnings' and choose a smaller angle instead."
)


class AnalysisAgent:
    """Research in, structured :class:`StoryBlueprint` out."""

    def __init__(self, llm: LLMClient, reporter: StudioReporter | None = None) -> None:
        self.llm = llm
        self.reporter = reporter or StudioReporter(echo=False)

    def analyze(self, dossier: ResearchDossier, style_block: str = "") -> StoryBlueprint:
        """One call: read the dossier, commit to an angle, plan the beats."""
        self.reporter.agent("analysis", f"choosing an angle for: {dossier.topic}")
        blueprint = self.llm.complete_json(
            StoryBlueprint,
            agent="analysis",
            purpose="blueprint",
            system=ANALYSIS_SYSTEM,
            user=json.dumps(
                {
                    "topic": dossier.topic,
                    "claims": [claim.model_dump(mode="json") for claim in dossier.claims],
                    "timeline": [event.model_dump(mode="json") for event in dossier.timeline],
                    "figures": dossier.figures,
                    "conflicts": dossier.conflicts,
                    "open_questions": dossier.open_questions,
                    **({"channel_style": style_block} if style_block else {}),
                },
                ensure_ascii=False,
            ),
            temperature=0.6,
        )
        known_ids = {claim.id for claim in dossier.claims}
        referenced = {claim_id for beat in blueprint.beats for claim_id in beat.claim_ids}
        unknown = referenced - known_ids
        if unknown:
            raise ValueError(
                "the blueprint referenced claims that do not exist in the research: "
                + ", ".join(sorted(unknown))
            )
        self.reporter.detail("analysis", f"angle: {blueprint.angle}")
        self.reporter.detail("analysis", f"{len(blueprint.beats)} beats planned")
        return blueprint

    def reanalyze(self, dossier: ResearchDossier, finding_text: str) -> StoryBlueprint:
        """A rejected blueprint: re-run the analysis with the evaluator's complaint."""
        self.reporter.agent("analysis", "re-analysing after a rejection")
        return self.llm.complete_json(
            StoryBlueprint,
            agent="analysis",
            purpose="blueprint_revision",
            system=ANALYSIS_SYSTEM,
            user=(
                "The previous blueprint was rejected by the evaluator for:\n"
                f"{finding_text}\n\n"
                "Research:\n"
                + json.dumps(
                    [claim.model_dump(mode="json") for claim in dossier.claims], ensure_ascii=False
                )
            ),
            temperature=0.6,
        )
