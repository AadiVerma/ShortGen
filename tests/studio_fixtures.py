"""Scripted LLM answers and stub backends shared by the studio tests.

Everything here is deterministic: the studio agents get a QueueClient that
replays prepared JSON per purpose, so the whole orchestration loop runs
without any model, any API or the network. The production pipeline still
runs for real (fake models, real ffmpeg) via tests.helpers.

Ids are 1-based to match shortgen's scenes: beat b001 is scene s001.
"""

from __future__ import annotations

import json
from collections import defaultdict

from shortgen.studio.llm import LLMClient, LLMResponse
from shortgen.studio.research import SearchBackend, SearchHit

WIKI_URL = "https://en.wikipedia.org/wiki/Moonlight_Lighthouse"

#: What the extraction model returns: analysis only, citing source ids (S1...).
#: The agent turns S1 into the real URL when assembling the dossier.
DOSSIER = {
    "claims": [
        {
            "id": "c001",
            "text": "The Moonlight lighthouse was built in 1853.",
            "sources": ["S1"],
            "confidence": "high",
        },
        {
            "id": "c002",
            "text": "Keeper Mira lit the lamp during the storm of 1871.",
            "sources": ["S1"],
            "confidence": "high",
        },
        {
            "id": "c003",
            "text": "Twelve boats were wrecked on that coast before the lamp existed.",
            "sources": ["S1"],
            "confidence": "medium",
        },
    ],
    "timeline": [{"when": "1871", "what": "Mira lit the lamp in the storm", "sources": ["S1"]}],
    "figures": ["Mira"],
    "conflicts": [],
    "open_questions": [],
}

BLUEPRINT = {
    "topic": "the night the lighthouse saved a fleet",
    "angle": "the one night a single lamp decided everything",
    "logline": "A dark coast, a storm, and one keeper who would not let the light die.",
    "why_watch": "a true story where one person's action decided the fate of a fleet",
    "central_conflict": "a blacked-out coast against a storm",
    "stakes": "twelve boats had already been lost",
    "beats": [
        {
            "purpose": "hook",
            "goal": "grab attention",
            "emotional_target": "dread",
            "claim_ids": ["c002"],
        },
        {
            "purpose": "setup",
            "goal": "establish the place",
            "emotional_target": "unease",
            "claim_ids": ["c001"],
        },
        {
            "purpose": "rising",
            "goal": "raise the stakes",
            "emotional_target": "worry",
            "claim_ids": ["c003"],
        },
        {
            "purpose": "climax",
            "goal": "the lamp is lit",
            "emotional_target": "awe",
            "claim_ids": ["c002"],
        },
        {
            "purpose": "resolution",
            "goal": "land the ending",
            "emotional_target": "relief",
            "claim_ids": ["c002"],
        },
    ],
    "load_bearing_claims": ["c002", "c003"],
    "warnings": [],
    "created_at": "2026-11-22T00:00:00Z",
}

NARRATIONS = {
    "b001": "One storm in 1871 nearly ended a fleet. Until one keeper lit a single lamp.",
    "b002": "The Moonlight lighthouse had stood since 1853. But that night, its keeper was gone.",
    "b003": "Twelve boats had already been wrecked on that coast.",
    "b004": "Mira climbed the stairs with shaking hands, and lit the wick.",
}

BAD_ENDING = "By morning every boat was safe, and the lamp never went dark again."
GOOD_ENDING = "By morning, every boat was safe. Every one."


def script_beats(ending: str) -> list[dict]:
    return [
        {"id": "b001", "narration": NARRATIONS["b001"], "claim_ids": ["c002"], "mood": "dread"},
        {"id": "b002", "narration": NARRATIONS["b002"], "claim_ids": ["c001"], "mood": "unease"},
        {"id": "b003", "narration": NARRATIONS["b003"], "claim_ids": ["c003"], "mood": "worry"},
        {"id": "b004", "narration": NARRATIONS["b004"], "claim_ids": ["c002"], "mood": "awe"},
        {"id": "b005", "narration": ending, "claim_ids": ["c002"], "mood": "relief"},
    ]


SCRIPT_BAD = {
    "title": "The Night the Lamp Did Not Go Out",
    "hook": NARRATIONS["b001"],
    "beats": script_beats(BAD_ENDING),
    "closing_note": "",
    "created_at": "2026-11-22T00:00:00Z",
}

SCRIPT_GOOD = {**SCRIPT_BAD, "beats": script_beats(GOOD_ENDING)}

IMAGES = {
    "s001": "a dark stormy sea at night, huge waves, a distant unlit lighthouse",
    "s002": "an old stone lighthouse on a cliff in 1850s clothing style, no light",
    "s003": "wreckage of small wooden boats on rocks in a storm",
    "s004": "a woman with a lantern climbing a spiral stone staircase",
    "s005": "dawn over a calm sea, small boats sailing home, warm golden light",
}

CAMERAS = ["zoom_in", "pan_left", "zoom_out", "zoom_in", "zoom_out"]


def storyboard_scenes(narration_for_last: str) -> list[dict]:
    """One scene per beat: s001..s005 matching b001..b005."""
    beats = ["b001", "b002", "b003", "b004", "b005"]
    narrations = [NARRATIONS[beat] for beat in beats[:4]] + [narration_for_last]
    return [
        {
            "scene_id": f"s{index + 1:03d}",
            "beat_id": beats[index],
            "narration": narrations[index],
            "image_prompt": IMAGES[f"s{index + 1:03d}"],
            "negative_prompt": "",
            "camera": CAMERAS[index],
            "motion_prompt": "",
            "transition": "",
            "audio_cues": [],
            "continuity": "",
        }
        for index in range(5)
    ]


#: The storyboard that matches SCRIPT_BAD, used as a canned answer in tests.
STORYBOARD_SCENES = storyboard_scenes(BAD_ENDING)


def fact_check_answer(ending_supported: bool) -> str:
    """Round-dependent fact-check verdicts over the five beats."""
    beats = [
        (
            "b001",
            [
                ("a storm in 1871", "supported", "c002"),
                ("one keeper lit a single lamp", "supported", "c002"),
            ],
        ),
        ("b002", [("stood since 1853", "supported", "c001")]),
        ("b003", [("twelve boats wrecked", "supported", "c003")]),
        ("b004", [("Mira lit the wick", "supported", "c002")]),
        (
            "b005",
            [("the lamp never went dark again", "supported", "c002")]
            if ending_supported
            else [("the lamp never went dark again", "unsupported", "")],
        ),
    ]
    return json.dumps(
        {
            "beats": [
                {
                    "beat_id": beat_id,
                    "statements": [
                        {"text": text, "verdict": verdict, "claim_id": claim_id}
                        for text, verdict, claim_id in statements
                    ],
                }
                for beat_id, statements in beats
            ]
        }
    )


EMPTY_FINDINGS = json.dumps({"findings": []})


class QueueClient(LLMClient):
    """A deterministic client that pops one prepared answer per purpose."""

    def __init__(self, answers: dict[str, list[str]]) -> None:
        super().__init__()
        self.answers = defaultdict(list, {key: list(value) for key, value in answers.items()})
        self.supports_vision = False
        self.calls: list[str] = []

    def chat(self, messages, *, agent, purpose, max_tokens=4000, temperature=0.7):
        self.calls.append(purpose)
        queue = self.answers.get(purpose)
        if not queue:
            raise AssertionError(f"the test has no prepared answer for purpose '{purpose}'")
        response = LLMResponse(content=queue.pop(0), model="scripted", backend="scripted")
        self._record(agent, purpose, response)  # the budget tracker counts these
        return response

    def health(self) -> str:
        return "queue client (tests)"


class VisionClient(QueueClient):
    """The same, but claims vision so the frame-review path runs for real."""

    def __init__(self, answers: dict[str, list[str]]) -> None:
        super().__init__(answers)
        self.supports_vision = True


class StubBackend(SearchBackend):
    """A search backend that always returns the same Wikipedia-style hit."""

    name = "stub"

    def __init__(self, hits: list[SearchHit] | None = None) -> None:
        super().__init__()
        self.hits = (
            hits
            if hits is not None
            else [
                SearchHit(
                    url=WIKI_URL,
                    title="Moonlight Lighthouse",
                    snippet="built in 1853; keeper Mira lit the lamp during the storm of 1871",
                    body=(
                        "The Moonlight Lighthouse was built in 1853. Keeper Mira lit the lamp "
                        "during the storm of 1871, saving the remaining fleet. Twelve boats were "
                        "wrecked on that coast before the lamp existed."
                    ),
                )
            ]
        )

    def search(self, query: str, limit: int) -> list[SearchHit]:
        return self.hits[:limit]
