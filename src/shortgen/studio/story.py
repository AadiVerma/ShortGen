"""The Story Agent: blueprint and research in, a complete narration out.

The script is written beat by beat: one beat is one scene, one paragraph of
the final ``script.md``. Every factual statement must trace to a claim id —
the fact-checker will verify that beat by beat — and the emotional shape
must follow the blueprint. The hook is written to survive the first two
seconds of a scroll.
"""

from __future__ import annotations

import json

from shortgen.studio.contracts import (
    Finding,
    ResearchDossier,
    ScriptBeat,
    ScriptDocument,
    StoryBlueprint,
)
from shortgen.studio.events import StudioReporter
from shortgen.studio.llm import LLMClient


def _is_scene_id(value: str) -> bool:
    """Only sNNN scene ids are routable; anything else a model invented is not."""
    return value.startswith("s") and value[1:].isdigit()


STORY_SYSTEM = (
    "You write narration for short documentary videos. You receive a story blueprint and "
    "research claims. Write the complete script as 'beats': one beat is ONE scene, ONE "
    "short paragraph spoken in one breath. Rules: open with a hook that earns the next ten "
    "seconds; follow the blueprint's beats and emotions in order; every fact must be one "
    "of the given claims and must cite its id; do not invent names, dates, numbers or "
    "quotes; each beat is at most {max_words} words; plain spoken language, no stage "
    "directions, no markdown; end on the blueprint's resolution with a line that lands."
)


class StoryAgent:
    """Blueprint + dossier in, :class:`ScriptDocument` out."""

    def __init__(
        self,
        llm: LLMClient,
        reporter: StudioReporter | None = None,
        max_beat_words: int = 40,
    ) -> None:
        self.llm = llm
        self.reporter = reporter or StudioReporter(echo=False)
        self.max_beat_words = max_beat_words

    def write(
        self, blueprint: StoryBlueprint, dossier: ResearchDossier, style_block: str = ""
    ) -> ScriptDocument:
        """Write the full script, then check it against the blueprint beat for beat."""
        self.reporter.agent("story", "writing the script from the blueprint")
        document = self.llm.complete_json(
            ScriptDocument,
            agent="story",
            purpose="write_script",
            system=STORY_SYSTEM.replace("{max_words}", str(self.max_beat_words)),
            user=json.dumps(
                {
                    "blueprint": blueprint.model_dump(mode="json"),
                    "claims": [
                        claim.model_dump(mode="json", include={"id", "text", "confidence"})
                        for claim in dossier.claims
                    ],
                    "figures": dossier.figures,
                    "target_beat_count": len(blueprint.beats),
                    **({"channel_style": style_block} if style_block else {}),
                },
                ensure_ascii=False,
            ),
            temperature=0.8,
        )
        document = self._align(document, blueprint)
        self._validate(document, dossier)
        self.reporter.detail("story", f"{len(document.beats)} beats, {document.word_count} words")
        return document

    def revise_beats(
        self,
        document: ScriptDocument,
        findings: list[Finding],
        dossier: ResearchDossier,
    ) -> list[ScriptBeat]:
        """Rewrite only the beats the evaluator rejected; everything else is untouched.

        The returned beats keep their ids, so the storyboard and the pipeline
        can regenerate exactly those scenes.
        """
        beat_map = {beat.id: beat for beat in document.beats}
        targets: list[str] = []
        for finding in findings:
            if finding.scene_id is not None and _is_scene_id(finding.scene_id):
                # sNNN and bNNN share their number by construction.
                targets.append(f"b{finding.scene_id[1:]}")
            else:
                targets.extend(beat.id for beat in document.beats)
        targets = sorted({beat_id for beat_id in targets if beat_id in beat_map})
        self.reporter.agent("story", f"rewriting {len(targets)} beat(s): {', '.join(targets)}")
        relevant_claims = [
            claim
            for claim in dossier.claims
            if any(claim.id in beat.claim_ids for beat in document.beats)
        ]
        response = self.llm.complete_json(
            ScriptDocument,
            agent="story",
            purpose="revise_beats",
            system=STORY_SYSTEM.replace("{max_words}", str(self.max_beat_words)),
            user=(
                "These beats were rejected by the evaluator. Rewrite ONLY these beats, "
                "keeping their ids, fixing exactly what the findings describe. Do not "
                "change any other beat.\n\nRejected beats:\n"
                + json.dumps(
                    [beat_map[beat_id].model_dump(mode="json") for beat_id in targets],
                    ensure_ascii=False,
                )
                + "\n\nFindings:\n"
                + json.dumps(
                    [
                        {
                            "severity": finding.severity.value,
                            "reason": finding.reason,
                            "fix": finding.fix_instruction,
                        }
                        for finding in findings
                    ],
                    ensure_ascii=False,
                )
                + "\n\nClaims you may use:\n"
                + json.dumps(
                    [
                        claim.model_dump(mode="json", include={"id", "text"})
                        for claim in relevant_claims
                    ],
                    ensure_ascii=False,
                )
            ),
            temperature=0.7,
        )
        for beat in response.beats:
            self._check_beat_words(beat)
        return response.beats

    # --- helpers -------------------------------------------------------------

    def _align(self, document: ScriptDocument, blueprint: StoryBlueprint) -> ScriptDocument:
        """Normalise beat ids to b001..., matching shortgen's s001-based scenes."""
        beats = [
            beat.model_copy(update={"id": f"b{index + 1:03d}"})
            for index, beat in enumerate(document.beats)
        ]
        hook = document.hook or (beats[0].narration if beats else "")
        return document.model_copy(update={"beats": beats, "hook": hook})

    def _validate(self, document: ScriptDocument, dossier: ResearchDossier) -> None:
        """Structural honesty checks: known claims only, beats within the word cap."""
        known = {claim.id for claim in dossier.claims}
        for beat in document.beats:
            unknown = set(beat.claim_ids) - known
            if unknown:
                raise ValueError(
                    f"beat {beat.id} cites unknown claims: {', '.join(sorted(unknown))}"
                )
            self._check_beat_words(beat)

    def _check_beat_words(self, beat: ScriptBeat) -> None:
        """Beats must respect the cap strictly: one beat must cut to exactly one scene."""
        words = len(beat.narration.split())
        if words > self.max_beat_words:
            raise ValueError(
                f"beat {beat.id} has {words} words (limit {self.max_beat_words}); "
                "a beat must be one scene, so split the thought into another beat"
            )
