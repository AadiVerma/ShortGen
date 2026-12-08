"""The Research Agent: claims only ever exist with sources, and survive a skeptic."""

from __future__ import annotations

import json

import pytest

from shortgen.studio.contracts import Confidence
from shortgen.studio.research import ResearchAgent, grounding_ratio
from tests.studio_fixtures import DOSSIER, WIKI_URL, QueueClient, StubBackend


def make_agent(client: QueueClient | None = None, **overrides) -> ResearchAgent:
    """An agent over the stub backend, with scripted extraction answers."""
    answers = {
        "plan_queries": [json.dumps({"queries": ["moonlight lighthouse 1871"]})],
        "extract_dossier": [json.dumps(DOSSIER)],
        "skeptic_review": [
            json.dumps(
                {
                    "claims": [
                        {"claim_id": f"c00{i}", "verdict": "supported", "note": ""}
                        for i in range(1, 4)
                    ]
                }
            )
        ],
    }
    llm = client or QueueClient(answers)
    return ResearchAgent(llm=llm, backends=[StubBackend()], **overrides)


def test_research_produces_sourced_claims() -> None:
    dossier = make_agent().research("the night the lighthouse saved a fleet")
    assert [claim.id for claim in dossier.claims] == ["c001", "c002", "c003"]
    assert all(claim.source_urls == [WIKI_URL] for claim in dossier.claims)
    assert dossier.claims[2].confidence is Confidence.MEDIUM
    assert dossier.sources[0].url == WIKI_URL


def test_lexical_grounding_drops_invented_details() -> None:
    """A claim containing words the sources never use is dropped without a model."""
    rogue = dict(DOSSIER)
    rogue["claims"] = DOSSIER["claims"] + [
        {
            "id": "c004",
            "text": "The lighthouse keeper secretly sold umbrellas to penguins.",
            "sources": ["S1"],
            "confidence": "high",
        }
    ]
    scripted = QueueClient(
        {
            "plan_queries": [json.dumps({"queries": ["q"]})],
            "extract_dossier": [json.dumps(rogue)],
        }
    )
    agent = ResearchAgent(llm=scripted, backends=[StubBackend()], skeptic_mode="lexical")
    dossier = agent.research("topic")
    assert [claim.id for claim in dossier.claims] == ["c001", "c002", "c003"]


def test_lexical_grounding_keeps_paraphrased_facts() -> None:
    """A paraphrase whose names, numbers and dates appear in the source survives."""
    assert (
        grounding_ratio(
            "Mira lit the lamp in 1871",
            ["Keeper Mira lit the lamp during the storm of 1871, saving the fleet."],
        )
        >= 0.55
    )
    assert (
        grounding_ratio(
            "The keeper sold umbrellas to penguins in 1871.",
            ["Keeper Mira lit the lamp during the storm of 1871."],
        )
        < 0.55
    )


def test_llm_skeptic_mode_drops_unsupported_claims() -> None:
    verdicts = [
        {"claim_id": "c001", "verdict": "supported", "note": ""},
        {"claim_id": "c002", "verdict": "unsupported", "note": "not in the text"},
        {"claim_id": "c003", "verdict": "supported", "note": ""},
    ]
    answers = {
        "plan_queries": [json.dumps({"queries": ["q"]})],
        "extract_dossier": [json.dumps(DOSSIER)],
        "skeptic_review": [json.dumps({"claims": verdicts})],
    }
    agent = ResearchAgent(llm=QueueClient(answers), backends=[StubBackend()], skeptic_mode="llm")
    dossier = agent.research("topic")
    assert [claim.id for claim in dossier.claims] == ["c001", "c003"]


def test_llm_skeptic_mode_refuses_all_unsupported() -> None:
    verdicts = [{"claim_id": f"c00{i}", "verdict": "unsupported", "note": ""} for i in range(1, 4)]
    answers = {
        "plan_queries": [json.dumps({"queries": ["q"]})],
        "extract_dossier": [json.dumps(DOSSIER)],
        "skeptic_review": [json.dumps({"claims": verdicts})],
    }
    agent = ResearchAgent(llm=QueueClient(answers), backends=[StubBackend()], skeptic_mode="llm")
    with pytest.raises(RuntimeError, match="skeptic pass rejected every claim"):
        agent.research("topic")


def test_off_mode_keeps_assembled_claims() -> None:
    agent = ResearchAgent(
        llm=QueueClient(
            {
                "plan_queries": [json.dumps({"queries": ["q"]})],
                "extract_dossier": [json.dumps(DOSSIER)],
            }
        ),
        backends=[StubBackend()],
        skeptic_mode="off",
    )
    dossier = agent.research("topic")
    assert len(dossier.claims) == 3


def test_lexical_mode_refuses_when_nothing_grounds() -> None:
    invented = {
        "claims": [
            {"id": "c001", "text": "Zorblaxian moon crystals powered the lamp.", "sources": ["S1"]}
        ]
    }
    agent = ResearchAgent(
        llm=QueueClient(
            {
                "plan_queries": [json.dumps({"queries": ["q"]})],
                "extract_dossier": [json.dumps(invented)],
            }
        ),
        backends=[StubBackend()],
        skeptic_mode="lexical",
    )
    with pytest.raises(RuntimeError, match="no claim could be grounded"):
        agent.research("topic")


def test_research_needs_at_least_one_working_backend() -> None:
    class DeadBackend(StubBackend):
        name = "dead"

        def search(self, query: str, limit: int) -> list:
            return []

    agent = ResearchAgent(
        llm=QueueClient({"plan_queries": [json.dumps({"queries": ["q"]})]}),
        backends=[DeadBackend()],
    )
    with pytest.raises(RuntimeError, match="no sources could be retrieved"):
        agent.research("topic")


def test_claims_citing_unknown_sources_are_removed() -> None:
    rogue = dict(DOSSIER)
    rogue["claims"] = DOSSIER["claims"] + [
        {
            "id": "c004",
            "text": "a claim from nowhere",
            "sources": ["S99"],  # a source id the retrieval never produced
            "confidence": "high",
        }
    ]
    agent = ResearchAgent(
        llm=QueueClient(
            {
                "plan_queries": [json.dumps({"queries": ["q"]})],
                "extract_dossier": [json.dumps(rogue)],
            }
        ),
        backends=[StubBackend()],
        skeptic_mode="off",
    )
    dossier = agent.research("topic")
    assert [claim.id for claim in dossier.claims] == ["c001", "c002", "c003"]
    assert all(url == WIKI_URL for claim in dossier.claims for url in claim.source_urls)
