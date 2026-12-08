"""The Storyboard Agent: script in, a scene-by-scene production plan out.

Every beat becomes exactly one scene with a matching id (``b003`` -> ``s003``),
so the pipeline, the evaluator and the revision loop can all speak about the
same unit of work. The plan carries what the camera sees, how it moves, what
the transition into the next scene should feel like, and any non-voice audio
the scene needs — all of it meant to serve the narration, never compete with it.
"""

from __future__ import annotations

import json

from shortgen.studio.contracts import (
    Finding,
    ScenePlan,
    ScriptDocument,
    StoryBlueprint,
    Storyboard,
)
from shortgen.studio.events import StudioReporter
from shortgen.studio.llm import LLMClient

STORYBOARD_SYSTEM = (
    "You are a storyboard artist for short narrated videos. You receive the script beats "
    "(one beat = one scene) and any channel style notes. For each beat produce ONE scene: "
    "an image prompt describing exactly what the camera sees (subject, setting, light, "
    "composition; concrete enough that an image model draws it), one camera move chosen "
    "from: static, zoom_in, zoom_out, pan_left, pan_right, pan_up, pan_down; a motion "
    "prompt for what moves inside the frame; a transition into the next scene; audio cues "
    "beyond the narration; and a continuity note about matching the previous scene. "
    "Rules: scene ids must be s000, s001, ... in order and match the beat ids b000, b001, "
    "... one to one; every visual must illustrate what its narration says — never "
    "introduce a fact the narration does not state; keep a consistent look across scenes; "
    "keep every image_prompt under 40 words (an image model has to draw it)."
)


class StoryboardAgent:
    """Script in, :class:`Storyboard` out, with visual continuity enforced."""

    def __init__(self, llm: LLMClient, reporter: StudioReporter | None = None) -> None:
        self.llm = llm
        self.reporter = reporter or StudioReporter(echo=False)

    def plan(
        self, document: ScriptDocument, blueprint: StoryBlueprint, style_block: str = ""
    ) -> Storyboard:
        """Storyboard every beat in one call, then verify the 1:1 mapping."""
        self.reporter.agent("storyboard", f"storyboarding {len(document.beats)} scenes")
        storyboard = self.llm.complete_json(
            Storyboard,
            agent="storyboard",
            purpose="plan_scenes",
            system=STORYBOARD_SYSTEM,
            user=json.dumps(
                {
                    "beats": [beat.model_dump(mode="json") for beat in document.beats],
                    "story_angle": blueprint.angle,
                    "emotions": [beat.emotional_target for beat in blueprint.beats],
                    **({"channel_style": style_block} if style_block else {}),
                },
                ensure_ascii=False,
            ),
            max_tokens=7000,
            temperature=0.7,
        )
        storyboard = self._normalise(storyboard, document)
        self._validate(storyboard, document)
        self.reporter.detail("storyboard", f"{len(storyboard.scenes)} scenes planned")
        return storyboard

    def revise_scene(
        self,
        storyboard: Storyboard,
        findings: list[Finding],
        narration_map: dict[str, str],
    ) -> list[ScenePlan]:
        """Redo only the scenes the evaluator rejected; ids and narration stay."""
        scene_map = {scene.scene_id: scene for scene in storyboard.scenes}
        targets = [finding.scene_id for finding in findings if finding.scene_id]
        self.reporter.agent("storyboard", f"re-storyboarding: {', '.join(targets)}")
        response = self.llm.complete_json(
            Storyboard,
            agent="storyboard",
            purpose="revise_scenes",
            system=STORYBOARD_SYSTEM,
            user=(
                "These scenes were rejected. Rewrite ONLY these scenes with the same scene "
                "ids, fixing exactly what the findings describe.\n\nRejected scenes:\n"
                + json.dumps(
                    [scene_map[s].model_dump(mode="json") for s in targets if s in scene_map],
                    ensure_ascii=False,
                )
                + "\n\nFindings:\n"
                + json.dumps(
                    [
                        {
                            "severity": finding.severity.value,
                            "dimension": finding.dimension,
                            "reason": finding.reason,
                            "evidence": finding.evidence,
                            "fix": finding.fix_instruction,
                        }
                        for finding in findings
                    ],
                    ensure_ascii=False,
                )
                + "\n\nThe narration of each scene (unchangeable):\n"
                + json.dumps(narration_map, ensure_ascii=False)
            ),
            temperature=0.6,
        )
        for scene in response.scenes:
            if scene.scene_id not in scene_map:
                raise ValueError(f"revision produced an unknown scene id: {scene.scene_id}")
            # The caller's narration map is the source of truth: after a beat
            # rewrite it carries the NEW narration; when narration did not
            # change it is identical to the stored one.
            narration = narration_map.get(scene.scene_id) or scene_map[scene.scene_id].narration
            scene = scene.model_copy(update={"narration": narration})
            scene_map[scene.scene_id] = scene
        return [scene_map[s] for s in targets if s in scene_map]

    # --- helpers -------------------------------------------------------------

    def _normalise(self, storyboard: Storyboard, document: ScriptDocument) -> Storyboard:
        """Force the id mapping (bN -> sN, both 1-based) and narration verbatim."""
        beats = {f"b{index + 1:03d}": beat for index, beat in enumerate(document.beats)}
        scenes: list[ScenePlan] = []
        for index, scene in enumerate(storyboard.scenes):
            expected_scene = f"s{index + 1:03d}"
            beat = beats.get(f"b{index + 1:03d}")
            if beat is None:
                raise ValueError(
                    f"the storyboard returned {len(storyboard.scenes)} scenes for "
                    f"{len(document.beats)} beats"
                )
            scenes.append(
                scene.model_copy(
                    update={
                        "scene_id": expected_scene,
                        "beat_id": f"b{index + 1:03d}",
                        "narration": beat.narration,
                    }
                )
            )
        return storyboard.model_copy(update={"scenes": scenes})

    def _validate(self, storyboard: Storyboard, document: ScriptDocument) -> None:
        """The mapping must be exact: one scene per beat, narration verbatim."""
        if len(storyboard.scenes) != len(document.beats):
            raise ValueError(
                f"the storyboard has {len(storyboard.scenes)} scenes for "
                f"{len(document.beats)} beats"
            )
        for scene, beat in zip(storyboard.scenes, document.beats, strict=True):
            if scene.narration.strip() != beat.narration.strip():
                raise ValueError(
                    f"scene {scene.scene_id} does not carry its beat's narration verbatim"
                )
