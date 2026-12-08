"""The LLM layer every studio agent thinks with.

Two backends, selected by configuration (``studio.llm.backend``):

- ``ollama``: a local Ollama server (default ``http://127.0.0.1:11434``),
  which keeps everything on the machine and can serve vision models.
- ``openai``: any OpenAI-compatible chat API, pointed at with environment
  variables (``STUDIO_LLM_BASE_URL``, ``STUDIO_LLM_API_KEY``, optional
  ``STUDIO_LLM_MODEL``). Credentials only ever live in the environment.

Structured output goes through :meth:`LLMClient.complete_json`, which
instructs the model, extracts the JSON, validates it against a pydantic
schema, and on failure shows the model its own error and asks for a fix —
twice, then fails honestly with the raw answer saved for inspection.

Agents never talk to a backend directly; tests inject a scripted client.
"""

from __future__ import annotations

import abc
import base64
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from types import UnionType
from typing import Any, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel, Field, ValidationError

from shortgen.errors import ShortgenError

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma3:4b"
DEFAULT_NUM_CTX = 16384
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
REQUEST_TIMEOUT_S = 600.0  # a local 4B model can take minutes for one long JSON answer
DEFAULT_MAX_TOKENS = 6000  # generous: truncated JSON is the usual small-model failure

EnvVars = ("STUDIO_LLM_BACKEND", "STUDIO_LLM_BASE_URL", "STUDIO_LLM_API_KEY", "STUDIO_LLM_MODEL")


class LLMError(ShortgenError):
    """An LLM call failed, or would not produce valid JSON after retries."""


class ChatMessage(BaseModel):
    """One turn of a conversation; ``images_base64`` carries vision input."""

    role: str  # "system" | "user" | "assistant"
    content: str
    images_base64: list[str] = Field(default_factory=list)


class LLMResponse(BaseModel):
    """What one call returned, with honest token counts."""

    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    backend: str = ""
    latency_s: float = 0.0


UsageCallback = Callable[[str, str, "LLMResponse"], None]


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    """POST ``payload`` as JSON and return the parsed response, with clear errors."""
    _require_http_scheme(url)
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")  # noqa: S310
    request.add_header("Content-Type", "application/json")
    for name, value in headers.items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:  # noqa: S310
            data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
            return data
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"LLM HTTP {exc.code} from {url}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise LLMError(f"cannot reach the LLM at {url}: {exc}") from exc


def _require_http_scheme(url: str) -> None:
    """Only http(s) endpoints are ever contacted; anything else is a mistake."""
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in {"http", "https"}:
        raise LLMError(f"refusing to contact a non-http(s) endpoint: {url[:120]}")


class LLMClient(abc.ABC):
    """The only interface studio agents use to think."""

    #: Whether the backend can look at images (frame review needs it).
    supports_vision: bool = False

    def __init__(self, usage_callback: UsageCallback | None = None) -> None:
        self._usage_callback = usage_callback

    def set_usage_callback(self, callback: UsageCallback) -> None:
        """Attach the budget tracker; every backend reports through it."""
        self._usage_callback = callback

    @abc.abstractmethod
    def chat(
        self,
        messages: list[ChatMessage],
        *,
        agent: str,
        purpose: str,
        max_tokens: int = 4000,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """One chat completion, timed and counted."""

    @abc.abstractmethod
    def health(self) -> str:
        """One-line description of the backend for ``doctor``-style checks; raises if unusable."""

    def _record(self, agent: str, purpose: str, response: LLMResponse) -> None:
        if self._usage_callback is not None:
            self._usage_callback(agent, purpose, response)

    def complete_json(
        self,
        schema: type[T],
        *,
        agent: str,
        purpose: str,
        system: str,
        user: str,
        images_base64: list[str] | None = None,
        max_tokens: int = 4000,
        temperature: float = 0.7,
        retries: int = 2,
    ) -> T:
        """Ask for JSON matching ``schema`` and keep fixing it until it validates.

        The model sees the field list it must fill, then its own validation
        errors on a retry. After ``retries`` failed repairs this raises
        :class:`LLMError` with the last raw answer, so nothing is fabricated.
        """
        schema_hint = json.dumps(_schema_outline(schema), indent=1)
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=system),
            ChatMessage(
                role="user",
                content=(
                    f"{user}\n\n"
                    "Answer with ONLY one JSON object (no markdown fences, no prose), "
                    "replacing every <placeholder> with real content, matching exactly "
                    f"this shape:\n{schema_hint}"
                ),
                images_base64=images_base64 or [],
            ),
        ]
        history: list[ChatMessage] = []
        last_raw = ""
        attempts: list[tuple[int, str, str]] = []  # (attempt, error, raw)
        for attempt in range(1 + retries):
            call_messages = messages + history
            response = self.chat(
                call_messages,
                agent=agent,
                purpose=purpose,
                max_tokens=max_tokens,
                temperature=temperature if attempt == 0 else min(temperature, 0.2),
            )
            last_raw = response.content
            try:
                data = extract_json(response.content)
                return schema.model_validate(data)
            except (JSONExtractionError, ValidationError) as exc:
                detail = str(exc)[:1200]
                attempts.append((attempt + 1, detail, last_raw))
                log.warning(
                    "%s: %s produced invalid JSON (attempt %d): %s",
                    agent,
                    purpose,
                    attempt + 1,
                    detail,
                )
                history = [
                    ChatMessage(role="assistant", content=last_raw),
                    ChatMessage(
                        role="user",
                        content=(
                            "That JSON was invalid:\n"
                            f"{detail}\n\n"
                            "Fix it and return the corrected JSON object ONLY, no prose, "
                            "no fences. Output the COMPLETE object, every required field "
                            "filled; keep values short enough to finish. Use EXACTLY the "
                            "field names from this shape:\n"
                            f"{schema_hint}\n"
                            "Base every value only on the material in the original request; "
                            "stay on its topic."
                        ),
                    ),
                ]
        attempts_shown = "\n---\n".join(
            f"attempt {number} failed: {error}\nraw answer: {text[:600]}"
            for number, error, text in attempts
        )
        raise LLMError(
            f"{agent} could not produce valid JSON for '{purpose}' after {len(attempts)} "
            f"attempts.\n{attempts_shown}"
        )


class OllamaClient(LLMClient):
    """A local Ollama server. Vision works when the pulled model is multimodal.

    ``num_ctx`` raises the context window above Ollama's small default: the
    studio feeds agents whole source corpora, and a silently truncated prompt
    makes a small model answer about the wrong topic entirely.
    """

    supports_vision = True

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        usage_callback: UsageCallback | None = None,
        num_ctx: int = DEFAULT_NUM_CTX,
    ) -> None:
        super().__init__(usage_callback)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        agent: str,
        purpose: str,
        max_tokens: int = 4000,
        temperature: float = 0.7,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": message.role,
                    "content": message.content,
                    **({"images": message.images_base64} if message.images_base64 else {}),
                }
                for message in messages
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
            "keep_alive": "10m",
        }
        if _wants_json(messages):
            payload["format"] = "json"  # Ollama's constrained decoding; still verified after
        started = time.monotonic()
        data = _post_json(f"{self.base_url}/api/chat", payload, {})
        latency = time.monotonic() - started
        content = data.get("message", {}).get("content", "")
        response = LLMResponse(
            content=content,
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            model=self.model,
            backend="ollama",
            latency_s=latency,
        )
        self._record(agent, purpose, response)
        return response

    def health(self) -> str:
        data = _get_json(f"{self.base_url}/api/tags")
        names = [entry.get("name", "?") for entry in data.get("models", [])]
        if self.model not in names and not any(n.startswith(self.model) for n in names):
            raise LLMError(
                f"ollama at {self.base_url} does not have '{self.model}'. "
                f"Available: {', '.join(names) or 'none'}. Pull it with: ollama pull {self.model}"
            )
        return f"ollama {self.model} at {self.base_url}"


class OpenAICompatClient(LLMClient):
    """Any OpenAI-compatible chat API; the key comes only from the environment."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        usage_callback: UsageCallback | None = None,
        supports_vision: bool = True,
    ) -> None:
        super().__init__(usage_callback)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.supports_vision = supports_vision

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        agent: str,
        purpose: str,
        max_tokens: int = 4000,
        temperature: float = 0.7,
    ) -> LLMResponse:
        payload_messages: list[dict[str, Any]] = []
        for message in messages:
            if message.images_base64 and self.supports_vision:
                parts: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
                parts.extend(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image}"},
                    }
                    for image in message.images_base64
                )
                payload_messages.append({"role": message.role, "content": parts})
            elif message.images_base64:
                raise LLMError(
                    f"model '{self.model}' was configured without vision, "
                    f"but '{purpose}' sent images"
                )
            else:
                payload_messages.append({"role": message.role, "content": message.content})
        payload = {
            "model": self.model,
            "messages": payload_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if _wants_json(messages):
            payload["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            {"Authorization": f"Bearer {self._api_key}"},
        )
        latency = time.monotonic() - started
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage", {})
        response = LLMResponse(
            content=choice.get("message", {}).get("content", ""),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            model=self.model,
            backend="openai",
            latency_s=latency,
        )
        self._record(agent, purpose, response)
        return response

    def health(self) -> str:
        data = _get_json(
            f"{self.base_url}/models", headers={"Authorization": f"Bearer {self._api_key}"}
        )
        count = len(data.get("data", []))
        return f"openai-compatible '{self.model}' at {self.base_url} ({count} models)"


class ScriptedClient(LLMClient):
    """A deterministic client for tests and dry runs: replays prepared answers.

    Each entry maps a purpose to either a JSON-shaped dict (validated into
    the answer) or a raw string. This is a test double, never shipped as a
    production option.
    """

    def __init__(
        self, answers: dict[str, str], usage_callback: UsageCallback | None = None
    ) -> None:
        super().__init__(usage_callback)
        self.answers = answers
        self.calls: list[tuple[str, str]] = []

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        agent: str,
        purpose: str,
        max_tokens: int = 4000,
        temperature: float = 0.7,
    ) -> LLMResponse:
        self.calls.append((agent, purpose))
        if purpose not in self.answers:
            raise LLMError(f"the scripted client has no answer prepared for purpose '{purpose}'")
        response = LLMResponse(
            content=self.answers[purpose],
            input_tokens=len(messages[-1].content) // 4,
            output_tokens=len(self.answers[purpose]) // 4,
            model="scripted",
            backend="scripted",
        )
        self._record(agent, purpose, response)
        return response

    def health(self) -> str:
        return "scripted client (tests)"


class JSONExtractionError(ValueError):
    """The model's answer contained no usable JSON object."""


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of an answer that may be fenced or chatty."""
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fenced:
        stripped = fenced.group(1)
    start = stripped.find("{")
    if start == -1:
        raise JSONExtractionError("the answer contains no '{' at all")
    candidate = _balanced_slice(stripped, start)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        repaired = _repair(candidate)
        try:
            data = json.loads(repaired)
        except json.JSONDecodeError:
            raise JSONExtractionError(f"not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise JSONExtractionError("the JSON is not an object")
    return data


def _balanced_slice(text: str, start: int) -> str:
    """The substring from ``start`` through its matching closing brace."""
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return text[start:]


def _repair(candidate: str) -> str:
    """Common single-issue repairs: trailing commas, smart quotes, early truncation."""
    candidate = candidate.replace("\u201c", '"').replace("\u201d", '"')
    candidate = candidate.replace("\u2018", "'").replace("\u2019", "'")
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    closed = _close_truncated(candidate)
    return closed


def _close_truncated(candidate: str) -> str:
    """Append the braces and brackets a truncated answer is still missing.

    Small models sometimes stop mid-JSON ("...\n],\n  "). If what they said
    before stopping is complete, closing the structure recovers it; if not,
    validation rejects it anyway, so this can never fabricate content.
    """
    stack: list[str] = []
    in_string = False
    escape = False
    for char in candidate:
        if in_string:
            escape = not escape if char == "\\" else escape
            in_string = char != '"' or escape
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]" and _matches(stack, char):
            stack.pop()
    if in_string:
        candidate += '"'
    closing = "".join("}" if bracket == "{" else "]" for bracket in reversed(stack))
    candidate = candidate.rstrip()
    if candidate.endswith(","):
        candidate = candidate[:-1]
    return candidate + closing


def _matches(stack: list[str], char: str) -> bool:
    """Whether ``char`` closes the bracket currently on top of the stack."""
    pairs = {("{", "}"), ("[", "]")}
    return bool(stack) and (stack[-1], char) in pairs


def _schema_outline(schema: type[BaseModel]) -> dict[str, Any]:
    """A fillable example of a schema: every field, concrete enough for a small model.

    Fields show their expected kind and, for enums, the allowed values; nested
    models appear as one example object inside their list. Placeholder values
    carry the field's own name, so "fill every `<field>`" is a complete
    instruction even for a 4-parameter local model.
    """
    outline: dict[str, Any] = {}
    for name, field in schema.model_fields.items():
        outline[name] = _field_outline(name, field.annotation)
    return outline


def _field_outline(name: str, annotation: Any) -> Any:
    """One field's fillable placeholder, nested one level for lists of models."""
    if _is_optional(annotation):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        return _field_outline(name, args[0]) if args else None
    origin = get_origin(annotation)
    if origin is list:
        return _list_outline(name, get_args(annotation))
    if isinstance(annotation, type):
        return _plain_outline(name, annotation)
    return f"<{name}>"


def _list_outline(name: str, args: tuple[type, ...]) -> list[Any]:
    """The placeholder for a list field: one example item."""
    (item,) = args or (str,)
    if isinstance(item, type) and issubclass(item, BaseModel):
        return [_schema_outline(item)]
    if isinstance(item, type) and issubclass(item, StrEnum):
        return [" | ".join(member.value for member in item)]
    return [f"<{name}>"]


def _plain_outline(name: str, annotation: type) -> Any:
    """The placeholder for a scalar or nested-model field."""
    if issubclass(annotation, StrEnum):
        return " | ".join(member.value for member in annotation)
    if issubclass(annotation, BaseModel):
        return _schema_outline(annotation)
    if issubclass(annotation, bool):
        return True
    if issubclass(annotation, int):
        return 0
    if issubclass(annotation, float):
        return 0.0
    return f"<{name}>"


def _is_optional(annotation: Any) -> bool:
    """Whether the annotation is Optional (Union with None)."""
    origin = get_origin(annotation)
    return origin is Union or (origin is UnionType and type(None) in get_args(annotation))


def _wants_json(messages: list[ChatMessage]) -> bool:
    """Whether the last user turn asked for JSON (our structured-output protocol)."""
    return any("JSON object" in message.content for message in messages if message.role == "user")


def image_file_to_base64(path: Path) -> str:
    """Read an image and encode it for a vision call."""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def select_client(
    env: dict[str, str],
    config: dict[str, Any],
    usage_callback: UsageCallback | None = None,
) -> LLMClient:
    """Build the configured client, or fail with a message that names the fix.

    Selection order: the config's explicit backend, else ``auto`` uses an
    OpenAI-compatible API when ``STUDIO_LLM_API_KEY`` is set, else ollama.
    """
    backend = str(config.get("backend", "auto")).lower()
    model = str(config.get("model", "")).strip()
    base_url = str(config.get("base_url", "")).strip()
    api_key = env.get("STUDIO_LLM_API_KEY", "")
    if backend in {"auto", "openai"} and api_key:
        return OpenAICompatClient(
            model=model or env.get("STUDIO_LLM_MODEL", "") or DEFAULT_OPENAI_MODEL,
            base_url=base_url or env.get("STUDIO_LLM_BASE_URL", "") or "https://api.openai.com/v1",
            api_key=api_key,
            usage_callback=usage_callback,
        )
    if backend == "openai":
        raise LLMError(
            "studio.llm.backend is 'openai' but STUDIO_LLM_API_KEY is not set; "
            "put the key in your environment or .env file"
        )
    return OllamaClient(
        model=model or DEFAULT_OLLAMA_MODEL,
        base_url=base_url or DEFAULT_OLLAMA_URL,
        usage_callback=usage_callback,
        num_ctx=int(config.get("num_ctx") or DEFAULT_NUM_CTX),
    )


def _get_json(url: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
    """GET a JSON endpoint with clear errors."""
    _require_http_scheme(url)
    request = urllib.request.Request(url, headers=headers or {})  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310
            data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
            return data
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        raise LLMError(f"cannot reach {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise LLMError(f"{url} did not answer with JSON: {exc}") from exc
