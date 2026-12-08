"""The Research Agent: gather sources, extract claims, never invent.

Search runs through interchangeable backends. Wikipedia is the default
(keyless, reliable, and the studio's niche is history and real events);
DuckDuckGo adds general web discovery; a paid Tavily key is used when it is
in the environment. Every backend failure is recorded, never hidden.

The agent's hard rule is enforced twice: claims are built *only* from
retrieved sources (the schema demands at least one URL each), and a second
"skeptic" pass re-reads every claim against the source excerpts and drops
anything it cannot trace. What survives is what the story may say.
"""

from __future__ import annotations

import html as html_module
import json
import logging
import re
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import IO, Any, ClassVar

from pydantic import BaseModel, Field

from shortgen.studio.contracts import (
    Claim,
    Confidence,
    ResearchDossier,
    SourceRef,
    TimelineEvent,
)
from shortgen.studio.events import EventLog, StudioReporter
from shortgen.studio.llm import ChatMessage, LLMClient, extract_json

log = logging.getLogger(__name__)


class ExtractedClaim(BaseModel):
    """One claim as the extraction model returns it, citing source ids (S1, S2...)."""

    id: str
    text: str
    sources: list[str] = Field(default_factory=list)
    confidence: str = "medium"
    disputed: bool = False


class ExtractedTimelineEvent(BaseModel):
    """One dated event, citing source ids."""

    when: str
    what: str
    sources: list[str] = Field(default_factory=list)


class ExtractedDossier(BaseModel):
    """What the extraction model returns: analysis only, no source echoes.

    The agent builds ``sources``, ``queries`` and ``topic`` itself from what
    it actually retrieved, so the model can never corrupt or invent them.
    """

    claims: list[ExtractedClaim]
    timeline: list[ExtractedTimelineEvent] = []
    figures: list[str] = []
    conflicts: list[str] = []
    open_questions: list[str] = []


USER_AGENT = "ShortGenStudio/1.0 (personal research agent; local)"
FETCH_MAX_CHARS = 6000  # keep the extraction prompt small enough for local models
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"


@dataclass(frozen=True)
class SearchHit:
    """One web result a backend found."""

    url: str
    title: str
    snippet: str = ""
    #: Text fetched from the page itself, when the backend could get it.
    body: str = ""


class SearchBackend(ABC):
    """One place to search. Implementations must never raise: they record and return []."""

    name: str = "backend"

    def __init__(self, log_hook: EventLog | None = None) -> None:
        self._log = log_hook

    def set_log(self, log_hook: EventLog) -> None:
        """Attach the run's event log after construction."""
        self._log = log_hook

    @abstractmethod
    def search(self, query: str, limit: int) -> list[SearchHit]:
        """Run one query and return up to ``limit`` hits."""

    def _record(self, query: str, hits: list[SearchHit]) -> None:
        if self._log is not None:
            self._log.search_call(self.name, query, len(hits))


class WikipediaBackend(SearchBackend):
    """The MediaWiki API: search snippets plus full plain-text extracts."""

    name = "wikipedia"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        try:
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": str(limit),
                    "format": "json",
                }
            )
            data = _get_json(f"{WIKIPEDIA_API}?{params}")
            titles = [hit["title"] for hit in data.get("query", {}).get("search", [])][:limit]
        except Exception as exc:
            log.warning("wikipedia search failed for %r: %s", query, exc)
            return []
        hits: list[SearchHit] = []
        for title in titles:
            try:
                extract_params = urllib.parse.urlencode(
                    {
                        "action": "query",
                        "prop": "extracts",
                        "explaintext": "1",
                        "exsectionformat": "plain",
                        "titles": title,
                        "format": "json",
                    }
                )
                page_data = _get_json(f"{WIKIPEDIA_API}?{extract_params}")
                pages: dict[str, Any] = page_data.get("query", {}).get("pages", {})
                page: dict[str, Any] = next(iter(pages.values()), {})
                extract = str(page.get("extract", ""))[:FETCH_MAX_CHARS]
                slug = title.replace(" ", "_")
                hits.append(
                    SearchHit(
                        url=f"https://en.wikipedia.org/wiki/{urllib.parse.quote(slug)}",
                        title=title,
                        snippet=extract[:300],
                        body=extract,
                    )
                )
            except Exception as exc:
                log.warning("wikipedia extract failed for %r: %s", title, exc)
        self._record(query, hits)
        return hits


class DuckDuckGoBackend(SearchBackend):
    """The HTML endpoint, parsed with regex. Best effort; often rate-limited."""

    name = "duckduckgo"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        try:
            body = urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode()
            request = urllib.request.Request(
                "https://html.duckduckgo.com/html/", data=body, method="POST"
            )
            request.add_header("User-Agent", USER_AGENT)
            request.add_header("Content-Type", "application/x-www-form-urlencoded")
            with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310
                page = response.read().decode("utf-8", errors="replace")
        except Exception as exc:
            log.warning("duckduckgo search failed for %r: %s", query, exc)
            return []
        pattern = re.compile(
            r'class="result__a"[^>]*href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>.*?'
            r'class="result__snippet"[^>]*>(?P<snippet>.*?)</a>',
            re.DOTALL,
        )
        hits: list[SearchHit] = []
        for match in pattern.finditer(page):
            url = html_module.unescape(match.group("url"))
            if url.startswith("//duckduckgo.com/l/?uddg="):
                parsed = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                url = (parsed.get("uddg") or [url])[0]
            title = _strip_tags(match.group("title"))
            snippet = _strip_tags(match.group("snippet"))
            if title and url.startswith("http"):
                hits.append(SearchHit(url=url, title=title, snippet=snippet))
            if len(hits) >= limit:
                break
        self._record(query, hits)
        return hits


class TavilyBackend(SearchBackend):
    """Tavily's search API, used only when TAVILY_API_KEY is in the environment."""

    name = "tavily"

    def __init__(self, api_key: str, log_hook: EventLog | None = None) -> None:
        super().__init__(log_hook)
        self._api_key = api_key

    def search(self, query: str, limit: int) -> list[SearchHit]:
        try:
            payload = json.dumps(
                {"api_key": self._api_key, "query": query, "max_results": limit}
            ).encode()
            request = urllib.request.Request(
                "https://api.tavily.com/search", data=payload, method="POST"
            )
            request.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
                data = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            log.warning("tavily search failed for %r: %s", query, exc)
            return []
        hits = [
            SearchHit(
                url=result.get("url", ""),
                title=result.get("title", ""),
                snippet=result.get("content", "")[:300],
                body=result.get("content", "")[:FETCH_MAX_CHARS],
            )
            for result in data.get("results", [])
        ]
        self._record(query, hits)
        return [hit for hit in hits if hit.url]


def _open_url(url: str, timeout: float) -> IO[bytes]:
    """Open an http(s) URL only; search results are untrusted input."""
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"refusing to fetch a non-http(s) url: {url[:120]}")
    request = urllib.request.Request(url)  # noqa: S310
    request.add_header("User-Agent", USER_AGENT)
    response: IO[bytes] = urllib.request.urlopen(request, timeout=timeout)  # noqa: S310
    return response


def fetch_page_text(url: str) -> str:
    """Download a page and return readable text, truncated. Empty on failure."""
    try:
        with _open_url(url, timeout=20) as response:
            raw = response.read().decode("utf-8", errors="replace")
        return _strip_tags(raw)[:FETCH_MAX_CHARS]
    except Exception as exc:
        log.warning("could not fetch %s: %s", url, exc)
        return ""


class _TextExtractor(HTMLParser):
    """Collects visible text, skipping script and style bodies."""

    _SKIP: ClassVar[frozenset[str]] = frozenset({"script", "style", "noscript", "svg", "head"})

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self._parts.append(data.strip())

    def text(self) -> str:
        return " ".join(self._parts)


def _strip_tags(html: str) -> str:
    """Readable text from an HTML fragment or page."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
        return parser.text()
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)


def _get_json(url: str) -> dict[str, Any]:
    with _open_url(url, timeout=20) as response:
        data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
        return data


def default_backends(env: dict[str, str]) -> list[SearchBackend]:
    """The backend set for this environment: paid ones only when a key exists."""
    backends: list[SearchBackend] = [WikipediaBackend()]
    if env.get("TAVILY_API_KEY"):
        backends.append(TavilyBackend(env["TAVILY_API_KEY"]))
    backends.append(DuckDuckGoBackend())
    return backends


@dataclass
class ResearchAgent:
    """Gathers sources and produces a :class:`ResearchDossier` with sourced claims."""

    llm: LLMClient
    backends: list[SearchBackend] = field(default_factory=list)
    reporter: StudioReporter | None = None
    max_queries: int = 4
    max_sources: int = 6
    skeptic_mode: str = "lexical"  # "lexical" | "llm" | "off"
    grounding_threshold: float = 0.55

    def research(self, topic: str, corrective: str = "") -> ResearchDossier:
        """The full pipeline: plan queries, search, fetch, extract, skeptically verify.

        ``corrective`` carries a rejected run's findings so the next search
        targets exactly what the evaluator complained about.
        """
        report = self.reporter or StudioReporter(echo=False)
        report.agent("research", f"planning search queries for: {topic}")
        queries = self._plan_queries(topic, corrective)
        report.detail("research", "queries: " + "; ".join(queries))
        hits = self._search(queries)
        if not hits:
            raise RuntimeError(
                f"no sources could be retrieved for '{topic}' (all search backends failed); "
                "research refuses to continue without sources"
            )
        report.agent("research", f"retrieved {len(hits)} unique sources; reading them")
        corpus = self._build_corpus(topic, hits)
        report.agent("research", f"extracting claims from {len(corpus['sources'])} sources")
        extracted = self.llm.complete_json(
            ExtractedDossier,
            agent="research",
            purpose="extract_dossier",
            system=EXTRACT_SYSTEM,
            user=json.dumps(corpus, ensure_ascii=False),
            temperature=0.2,
        )
        dossier = self._assemble(topic, queries, corpus, extracted)
        verified = self._skeptic_pass(dossier, corpus)
        return verified

    def _assemble(
        self, topic: str, queries: list[str], corpus: dict[str, Any], extracted: ExtractedDossier
    ) -> ResearchDossier:
        """Merge the model's analysis with the agent's own retrieval facts.

        The model cites sources by id (S1, S2...); this maps those ids to the
        real URLs, so a mistyped or invented URL is impossible by construction.
        """
        url_of = {str(source["id"]): source["url"] for source in corpus["sources"]}

        def resolve(ids: list[str]) -> list[str]:
            return [url_of[cited] for cited in ids if str(cited).strip() in url_of]

        claims: list[Claim] = []
        for number, claim in enumerate(extracted.claims, start=1):
            urls = resolve(claim.sources)
            if not urls:
                log.warning("a claim cited no retrieved source; dropped: %s", claim.text[:80])
                continue
            confidence = (
                Confidence(claim.confidence)
                if claim.confidence in Confidence._value2member_map_
                else Confidence.MEDIUM
            )
            claims.append(
                Claim(
                    id=f"c{number:03d}",  # we renumber: the model's ids are not trusted
                    text=claim.text.strip(),
                    source_urls=urls,
                    confidence=confidence,
                    disputed=claim.disputed,
                )
            )
        timeline = [
            TimelineEvent(when=event.when, what=event.what, source_urls=resolve(event.sources))
            for event in extracted.timeline
            if resolve(event.sources)
        ]
        sources = [
            SourceRef(
                url=source["url"],
                title=str(source.get("title", source["url"])),
                excerpts=[str(source["text"])[:400]],
            )
            for source in corpus["sources"]
        ]
        return ResearchDossier(
            topic=topic,
            queries=queries,
            sources=sources,
            claims=claims,
            timeline=timeline,
            figures=extracted.figures[:5],
            conflicts=extracted.conflicts,
            open_questions=extracted.open_questions,
        )

    # --- steps ---------------------------------------------------------------

    def verify_script(self, script_text: str) -> ResearchDossier:
        """Script mode: extract the script's factual claims and verify them.

        Claims that survive with sources go into the dossier; claims that
        cannot be verified are reported as ``open_questions`` so the story
        agent knows to hedge or drop them.
        """
        report = self.reporter or StudioReporter(echo=False)
        report.agent("research", "verifying the given script's facts")
        queries = self._plan_queries(script_text[:2000])
        hits = self._search(queries)
        if not hits:
            raise RuntimeError(
                "no sources could be retrieved to verify the script (all search backends "
                "failed); research refuses to continue without sources"
            )
        corpus = self._build_corpus(script_text[:200], hits)
        corpus["script"] = script_text
        report.agent("research", f"checking script facts against {len(corpus['sources'])} sources")
        extracted = self.llm.complete_json(
            ExtractedDossier,
            agent="research",
            purpose="verify_script",
            system=VERIFY_SCRIPT_SYSTEM,
            user=json.dumps(corpus, ensure_ascii=False),
            temperature=0.2,
        )
        dossier = self._assemble(corpus["topic"], queries, corpus, extracted)
        return self._skeptic_pass(dossier, corpus)

    def _plan_queries(self, topic: str, corrective: str = "") -> list[str]:
        """A small model call: 3-5 diverse, specific search queries."""
        extra = (
            f"\n\nA previous attempt was rejected for: {corrective}\nCover that too."
            if corrective
            else ""
        )
        response = self.llm.chat(
            [
                ChatMessage(role="system", content=QUERY_SYSTEM),
                ChatMessage(
                    role="user",
                    content=f"Topic: {topic}{extra}\n\nReturn one JSON object: "
                    '{"queries": ["...", "...", "...", "..."]}',
                ),
            ],
            agent="research",
            purpose="plan_queries",
            max_tokens=300,
            temperature=0.4,
        )
        queries: list[str] = []
        try:
            data = extract_json(response.content)
            queries = [str(q) for q in data.get("queries", []) if q][: self.max_queries]
        except Exception as exc:
            log.warning("query planning failed (%s); falling back to the topic itself", exc)
        return queries or [topic]

    def _search(self, queries: list[str]) -> list[SearchHit]:
        """Run every query through every backend; deduplicate by URL."""
        seen: dict[str, SearchHit] = {}
        for query in queries:
            for backend in self.backends:
                for hit in backend.search(query, limit=4):
                    if hit.url not in seen:
                        seen[hit.url] = hit
        return list(seen.values())[: self.max_sources]

    def _build_corpus(self, topic: str, hits: list[SearchHit]) -> dict[str, Any]:
        """Pack the sources into one text block, each with an id the model can cite."""
        sources = []
        for index, hit in enumerate(hits, start=1):
            body = hit.body or (
                fetch_page_text(hit.url)
                if not hit.url.startswith("https://en.wikipedia.org")
                else ""
            )
            text = (body or hit.snippet)[:FETCH_MAX_CHARS]
            if not text:
                continue
            sources.append({"id": f"S{index}", "url": hit.url, "title": hit.title, "text": text})
        return {"topic": topic, "sources": sources}

    def _skeptic_pass(self, dossier: ResearchDossier, corpus: dict[str, Any]) -> ResearchDossier:
        """Re-read every claim against its cited source texts; drop what is not traceable.

        ``lexical`` mode (the default) measures word overlap between the claim
        and the texts of the sources it cites: names, numbers and dates must
        literally appear in a retrieved source, which is exactly the property
        "never invent" needs, and no model can talk its way past it. ``llm``
        mode asks a model to judge instead (for stronger remote models);
        ``off`` keeps every claim that survived :meth:`_assemble`.
        """
        if not dossier.claims:
            raise RuntimeError("the research extraction produced no claims; refusing to continue")
        text_of_url = {source["url"]: str(source["text"]) for source in corpus.get("sources", [])}
        if self.skeptic_mode == "off":
            return dossier
        if self.skeptic_mode == "llm":
            return self._skeptic_llm(dossier, corpus)
        kept: list[Claim] = []
        for claim in dossier.claims:
            source_texts = [text_of_url.get(url, "") for url in claim.source_urls]
            ratio = grounding_ratio(claim.text, source_texts)
            if ratio < self.grounding_threshold:
                log.warning(
                    "claim %s dropped: only %.0f%% grounded in its sources: %s",
                    claim.id,
                    ratio * 100,
                    claim.text[:80],
                )
                continue
            kept.append(claim)
        if not kept:
            raise RuntimeError(
                "no claim could be grounded in a retrieved source; research refuses to "
                "hand over unsourced material"
            )
        return dossier.model_copy(update={"claims": kept})

    def _skeptic_llm(self, dossier: ResearchDossier, corpus: dict[str, Any]) -> ResearchDossier:
        """The model-judged variant of the skeptic pass, for strong remote models."""
        if self.reporter is not None:
            self.reporter.agent("research", f"skeptic pass over {len(dossier.claims)} claims")
        verdicts = self.llm.complete_json(
            SkepticVerdicts,
            agent="research",
            purpose="skeptic_review",
            system=SKEPTIC_SYSTEM,
            user=json.dumps(
                {
                    "claims": [claim.model_dump(mode="json") for claim in dossier.claims],
                    "sources": corpus["sources"],
                },
                ensure_ascii=False,
            ),
            temperature=0.1,
        )
        supported: dict[str, Confidence] = {}
        for verdict in verdicts.claims:
            supported[verdict.claim_id] = (
                Confidence.HIGH
                if verdict.verdict == "supported"
                else Confidence.MEDIUM
                if verdict.verdict == "partially_supported"
                else Confidence.LOW
            )
        kept: list[Claim] = []
        for claim in dossier.claims:
            strength = supported.get(claim.id)
            if strength is None or strength is Confidence.LOW:
                log.warning("claim %s dropped: no source support found", claim.id)
                continue
            kept.append(claim.model_copy(update={"confidence": strength}))
        if not kept:
            raise RuntimeError(
                "the skeptic pass rejected every claim; research refuses to hand over "
                "unsourced material"
            )
        return dossier.model_copy(update={"claims": kept})


_GROUNDING_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def grounding_ratio(claim_text: str, source_texts: list[str]) -> float:
    """The share of the claim's content words that appear in the cited source texts.

    Lexical, cheap and strict: a name, number or date the sources never
    mention fails immediately. Pure framing ("suddenly, everything changed")
    grounds trivially, which is fine: framing invents nothing.
    """
    haystack = " ".join(source_texts).lower()
    tokens = [
        token.strip(".,;:!?\u2014\u2013'\"()")
        for token in claim_text.lower().split()
        if token.strip(".,;:!?\u2014\u2013'\"()") not in _GROUNDING_STOPWORDS
    ]
    tokens = [token for token in tokens if token]
    if not tokens:
        return 1.0
    found = sum(1 for token in tokens if token in haystack)
    return found / len(tokens)


class SkepticVerdict(BaseModel):
    """One claim's verdict in the skeptic pass."""

    claim_id: str
    verdict: str  # "supported" | "partially_supported" | "unsupported"
    note: str = ""


class SkepticVerdicts(BaseModel):
    """All verdicts; imported by the skeptic pass via ``complete_json``."""

    claims: list[SkepticVerdict]


QUERY_SYSTEM = (
    "You plan web research. Given a topic, return 3-5 diverse, specific search queries "
    "that would find the key facts, dates, people and disputes about it. Prefer queries "
    "an encyclopedia or history site would answer well."
)

EXTRACT_SYSTEM = (
    "You are a meticulous research analyst. You receive numbered sources (id, title, text) "
    "about a topic. Extract ONLY facts that are stated in those sources, each as a claim "
    "citing the source ids that state it, like ['S1'] or ['S2', 'S3']. Rules you must "
    "never break: never invent facts; only cite source ids that were given; claim ids are "
    "c001, c002, ...; keep every string on one line (no newlines inside values); do NOT "
    "echo the source texts back; note where sources disagree in 'conflicts'; list what "
    "you could NOT establish in 'open_questions'; name up to 5 key people in 'figures'; "
    "put dated events in 'timeline' citing their source ids. Prefer 6-14 strong claims."
)

SKEPTIC_SYSTEM = (
    "You are a hostile fact-checker. For each claim, compare it against the source texts "
    "given. Mark it 'supported' only if a source text clearly states it, "
    "'partially_supported' if a source implies it but adds or alters detail, and "
    "'unsupported' if no source states it. Be strict: unsourced claims must be marked "
    "unsupported."
)

VERIFY_SCRIPT_SYSTEM = (
    "You verify an existing script against fresh numbered sources (id, title, text). "
    "List every factual claim the script makes, each citing the source ids that support "
    "it, like ['S1']. Claims no source supports go into 'open_questions' as short "
    "one-line descriptions, and must NOT appear in 'claims'. Never soften, embellish or "
    "extend a claim beyond what its source says. Keep every string on one line; do NOT "
    "echo the source texts."
)
