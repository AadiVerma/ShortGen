"""The LLM layer: JSON extraction, repair, retry, and backend selection."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from shortgen.studio.llm import (
    JSONExtractionError,
    LLMError,
    OpenAICompatClient,
    extract_json,
    select_client,
)
from tests.studio_fixtures import EMPTY_FINDINGS, QueueClient


class Answer(BaseModel):
    name: str
    count: int


def test_extracts_a_bare_json_object() -> None:
    assert extract_json('{"name": "x", "count": 2}') == {"name": "x", "count": 2}


def test_extracts_json_from_markdown_fences() -> None:
    text = 'Here you go:\n```json\n{"name": "x", "count": 2}\n```\nDone.'
    assert extract_json(text) == {"name": "x", "count": 2}


def test_extracts_json_from_chatty_answers() -> None:
    text = 'Sure! {"name": "x", "count": 2} hope that helps'
    assert extract_json(text) == {"name": "x", "count": 2}


def test_repairs_trailing_commas_and_smart_quotes() -> None:
    assert extract_json('{"name": "x", "count": 2,}') == {"name": "x", "count": 2}
    assert extract_json("{“name”: “x”, “count”: 2}") == {"name": "x", "count": 2}


def test_nested_braces_inside_strings_do_not_confuse_the_slicer() -> None:
    text = '{"name": "a } brace", "count": 2}'
    assert extract_json(text) == {"name": "a } brace", "count": 2}


def test_no_json_at_all_is_an_error() -> None:
    with pytest.raises(JSONExtractionError):
        extract_json("I refuse to answer in JSON.")


def test_complete_json_validates_a_good_first_answer() -> None:
    client = QueueClient({"p": ['{"name": "x", "count": 2}']})
    answer = client.complete_json(Answer, agent="t", purpose="p", system="s", user="u")
    assert answer == Answer(name="x", count=2)


def test_complete_json_asks_the_model_to_fix_bad_json() -> None:
    client = QueueClient({"p": ["no json here", '{"name": "x", "count": 2}']})
    answer = client.complete_json(Answer, agent="t", purpose="p", system="s", user="u")
    assert answer.count == 2
    assert len(client.calls) == 2


def test_complete_json_fails_honestly_after_the_retries() -> None:
    client = QueueClient({"p": ["no json here", "still no json", "never"]})
    with pytest.raises(LLMError, match="could not produce valid JSON"):
        client.complete_json(Answer, agent="t", purpose="p", system="s", user="u", retries=2)


def test_complete_json_shows_validation_errors_on_retry() -> None:
    client = QueueClient({"p": ['{"name": "x"}', '{"name": "x", "count": 2}']})
    answer = client.complete_json(Answer, agent="t", purpose="p", system="s", user="u")
    assert answer.count == 2


class _Empty(BaseModel):
    findings: list = []


def test_empty_findings_answer_validates() -> None:
    client = QueueClient({"p": [EMPTY_FINDINGS]})
    answer = client.complete_json(_Empty, agent="t", purpose="p", system="s", user="u")
    assert answer.findings == []


def test_select_client_prefers_ollama_without_a_key() -> None:
    client = select_client({}, {"backend": "auto"})
    assert client.model  # an ollama client with the default model
    assert type(client).__name__ == "OllamaClient"


def test_select_client_uses_openai_compatible_when_a_key_is_set() -> None:
    client = select_client(
        {"STUDIO_LLM_API_KEY": "k", "STUDIO_LLM_BASE_URL": "https://api.example.com/v1"},
        {"backend": "auto", "model": "glm-4.7"},
    )
    assert isinstance(client, OpenAICompatClient)
    assert client.model == "glm-4.7"
    assert client.base_url == "https://api.example.com/v1"


def test_select_client_refuses_openai_without_a_key() -> None:
    with pytest.raises(LLMError, match="STUDIO_LLM_API_KEY"):
        select_client({}, {"backend": "openai"})
