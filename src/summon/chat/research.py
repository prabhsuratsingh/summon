"""``/research``: look up papers on arXiv and Semantic Scholar, so the model can answer
about work newer than its training data.

Both are free public APIs with structured results, so nothing is scraped. The two
searches run at the same time; papers found by both are merged (arXiv's abstract and
date, Semantic Scholar's citation count and venue). The model gets the papers as a
document plus an instruction to answer from them and cite them as [n].
"""

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any

import httpx2

from summon.core.errors import SummonError

ARXIV_URL = "https://export.arxiv.org/api/query"
S2_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = "title,abstract,year,publicationDate,authors,url,citationCount,venue,externalIds"
S2_KEY_URL = "https://www.semanticscholar.org/product/api#api-key-form"
TIMEOUT_S = 15.0
DEFAULT_PAPERS = 12
MAX_QUERIES = 3
MAX_PAPERS = 40
ABSTRACT_CHARS = 1200
# "Recent" (the default): the most relevant papers of the last year, newest first.
# Sorting arXiv by date alone surfaces noise: its word matching is loose
# ("interpretability" also matches "interpretation" in physics papers).
RECENT_DAYS = 365
USER_AGENT = "summon (research command)"

_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

# Words that describe the request rather than the topic ("latest papers on X").
_FILLER = {
    "latest", "recent", "recently", "newest", "new", "papers", "paper", "research",
    "articles", "article", "studies", "study", "publications", "work", "works", "on", "in",
    "about", "regarding", "the", "a", "an", "of", "for", "what", "which", "are", "is", "there",
    "any", "find", "show", "me", "give", "list", "top", "best", "most", "cited", "important",
    "key", "published", "released", "this", "year", "month", "week", "and", "to", "please",
    "or", "like", "similar", "do", "does", "can", "how", "i", "we", "you", "some", "other",
    "such", "as", "with", "that", "be", "using", "used", "know", "tell", "good", "exist",
    "exists", "available", "related", "out",
}  # fmt: skip

Sort = str  # "recent" | "cited"


@dataclass(frozen=True)
class Paper:
    title: str
    authors: tuple[str, ...]
    published: str  # YYYY-MM-DD, or YYYY when only the year is known
    abstract: str
    url: str
    arxiv_id: str | None = None
    citations: int | None = None
    venue: str = ""
    sources: tuple[str, ...] = ()

    @property
    def byline(self) -> str:
        names = list(self.authors[:3])
        if len(self.authors) > 3:
            names.append("et al.")
        return ", ".join(names)


@dataclass
class Results:
    query: str  # the topic actually searched for
    papers: list[Paper]
    notes: list[str]  # e.g. "Semantic Scholar was busy; arXiv results only."


# --------------------------------------------------------------------------- query


def topic(question: str) -> tuple[list[str], list[str]]:
    """The topic in a question: (quoted phrases, other words), with request words
    like "latest papers on" dropped."""
    phrases = [p.strip() for p in re.findall(r'"([^"]+)"', question) if p.strip()]
    rest = re.sub(r'"[^"]*"', " ", question)
    words = [w for w in re.findall(r"[\w\-+.]+", rest) if w.lower() not in _FILLER]
    words = [w.strip(".") for w in words if w.strip(".")]
    return phrases, words


def topic_text(question: str) -> str:
    phrases, words = topic(question)
    return " ".join([f'"{p}"' for p in phrases] + words)


def arxiv_query(question: str, since: date | None = None, loose: bool = False) -> str:
    """arXiv search syntax: every word or phrase (``loose``: any of them) in the title
    or abstract, and optionally submitted on or after ``since``."""
    phrases, words = topic(question)
    terms = [f'"{p}"' for p in phrases] + words
    if not terms:
        raise SummonError("What should summon research?", hint="/research sparse autoencoders")
    query = (" OR " if loose else " AND ").join(f"(ti:{t} OR abs:{t})" for t in terms)
    if loose and len(terms) > 1:
        query = f"({query})"
    if since is not None:
        query += f" AND submittedDate:[{since:%Y%m%d}0000 TO 299912312359]"
    return query


# --------------------------------------------------------------------------- arXiv


def search_arxiv(
    client: httpx2.Client, question: str, n: int, sort: Sort, today: date, loose: bool = False
) -> list[Paper]:
    since = today - timedelta(days=RECENT_DAYS) if sort == "recent" else None
    params: dict[str, Any] = {
        "search_query": arxiv_query(question, since, loose),
        "start": 0,
        "max_results": n,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    response = client.get(ARXIV_URL, params=params)
    response.raise_for_status()
    return parse_arxiv(response.text)


def parse_arxiv(xml: str) -> list[Paper]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise SummonError("arXiv sent a reply summon could not read") from exc
    papers = []
    for entry in root.findall("a:entry", _ATOM):
        raw_id = _text(entry, "a:id")
        if "/abs/" not in raw_id:
            continue  # the "no results" placeholder entry
        arxiv_id = re.sub(r"v\d+$", "", raw_id.split("/abs/", 1)[1])
        papers.append(
            Paper(
                title=_squash(_text(entry, "a:title")),
                authors=tuple(
                    _squash(_text(a, "a:name")) for a in entry.findall("a:author", _ATOM)
                ),
                published=_text(entry, "a:published")[:10],
                abstract=_squash(_text(entry, "a:summary")),
                url=f"https://arxiv.org/abs/{arxiv_id}",
                arxiv_id=arxiv_id,
                venue=_squash(_text(entry, "arxiv:journal_ref")),
                sources=("arXiv",),
            )
        )
    return papers


def _text(node: ET.Element, path: str) -> str:
    found = node.find(path, _ATOM)
    return (found.text or "") if found is not None else ""


def _squash(s: str) -> str:
    return " ".join(s.split())


# --------------------------------------------------------------------------- Semantic Scholar


def search_s2(
    client: httpx2.Client,
    question: str,
    n: int,
    sort: Sort,
    today: date,
    key: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Paper]:
    params: dict[str, Any] = {"query": topic_text(question), "limit": n, "fields": S2_FIELDS}
    if sort == "recent":
        params["publicationDateOrYear"] = f"{today - timedelta(days=RECENT_DAYS):%Y-%m-%d}:"
    headers = {"x-api-key": key} if key else {}
    attempts = 3 if key else 2  # without a key, 429 is the norm: don't hold arXiv's results up
    for attempt in range(attempts):
        response = client.get(S2_URL, params=params, headers=headers)
        if response.status_code != 429 or attempt == attempts - 1:
            break
        sleep(1.0 + attempt)
    if response.status_code == 429:
        raise RateLimited("Semantic Scholar")
    response.raise_for_status()
    return parse_s2(response.json())


def parse_s2(body: dict[str, Any]) -> list[Paper]:
    papers = []
    for item in body.get("data") or []:
        title = _squash(item.get("title") or "")
        if not title:
            continue
        ids = item.get("externalIds") or {}
        arxiv_id = ids.get("ArXiv")
        published = item.get("publicationDate") or str(item.get("year") or "")
        papers.append(
            Paper(
                title=title,
                authors=tuple(a.get("name", "") for a in item.get("authors") or []),
                published=published,
                abstract=_squash(item.get("abstract") or ""),
                url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else item.get("url") or "",
                arxiv_id=arxiv_id,
                citations=item.get("citationCount"),
                venue=_squash(item.get("venue") or ""),
                sources=("Semantic Scholar",),
            )
        )
    return papers


# --------------------------------------------------------------------------- both


class RateLimited(Exception):
    pass


def interleave(lists: list[list[Paper]]) -> list[Paper]:
    """Each source's best result, then each one's second best, and so on."""
    out: list[Paper] = []
    for i in range(max((len(x) for x in lists), default=0)):
        out.extend(x[i] for x in lists if i < len(x))
    return out


def merge(lists: list[list[Paper]]) -> list[Paper]:
    """One entry per paper: matched by arXiv id or by title."""
    papers: list[Paper] = []
    index: dict[str, int] = {}  # arXiv id or title key -> position in papers
    for found in lists:
        for p in found:
            keys = [k for k in (p.arxiv_id, _title_key(p.title)) if k]
            at = next((index[k] for k in keys if k in index), None)
            if at is None:
                at = len(papers)
                papers.append(p)
            else:
                old = papers[at]
                papers[at] = replace(
                    old,
                    abstract=old.abstract or p.abstract,
                    published=max(old.published, p.published, key=len),  # a full date wins
                    citations=old.citations if old.citations is not None else p.citations,
                    venue=old.venue or p.venue,
                    arxiv_id=old.arxiv_id or p.arxiv_id,
                    sources=tuple(dict.fromkeys(old.sources + p.sources)),
                )
            for k in keys:
                index[k] = at
    return papers


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def rank(papers: list[Paper], sort: Sort, n: int) -> list[Paper]:
    """The ``n`` most relevant papers (``papers`` is in relevance order), shown newest
    first; or the ``n`` most cited."""
    if sort == "cited":
        return sorted(papers, key=lambda p: -(p.citations or -1))[:n]
    return sorted(papers[:n], key=lambda p: p.published, reverse=True)


def search(
    question: str,
    n: int = DEFAULT_PAPERS,
    sort: Sort = "recent",
    client: httpx2.Client | None = None,
    today: date | None = None,
    s2_key: str | None = None,
    queries: list[str] | None = None,
) -> Results:
    """Search both sources at once and merge what comes back. ``queries``: search
    queries written by the model; without them, the question's own keywords."""
    today = today or date.today()
    queries = [q for q in queries or [] if any(topic(q))][:MAX_QUERIES]
    if not queries:
        arxiv_query(question)  # fails early, with a usage hint, on an empty topic
        queries = [topic_text(question)]
    own = client is None
    http = client or httpx2.Client(
        timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT}, follow_redirects=True
    )
    fetch = max(n, 10)  # fetch a few extra: some overlap, some lack abstracts
    notes: list[str] = []
    try:
        with ThreadPoolExecutor(max_workers=len(queries) + 1) as pool:
            s2_job = pool.submit(search_s2, http, queries[0], fetch, sort, today, s2_key)
            arxiv_jobs = [pool.submit(search_arxiv, http, q, fetch, sort, today) for q in queries]
            arxiv, arxiv_ok = _collect(arxiv_jobs)
            if arxiv_ok and sum(map(len, arxiv)) < min(n, 5):
                # Too few papers have every word: take papers with any of them instead.
                loose = [
                    pool.submit(search_arxiv, http, q, fetch, sort, today, True) for q in queries
                ]
                more, _ = _collect(loose)
                arxiv += more
            try:
                s2 = [s2_job.result()]
            except RateLimited:
                s2 = []
                notes.append(
                    "Semantic Scholar is busy; arXiv results only."
                    if s2_key
                    else "Semantic Scholar limits requests without a key; arXiv results only. "
                    "/research key adds a free key."
                )
            except (httpx2.HTTPError, SummonError, ValueError):
                s2 = []
                notes.append("Semantic Scholar did not answer; arXiv results only.")
    finally:
        if own:
            http.close()
    if not arxiv_ok:
        if not s2:
            raise SummonError(
                "Neither arXiv nor Semantic Scholar answered",
                hint="Check the internet connection and try again in a minute.",
            )
        notes.append("arXiv did not answer; Semantic Scholar results only.")
    papers = rank(merge([interleave([*arxiv, *s2])]), sort, n)
    return Results(" · ".join(queries), papers, notes)


def _collect(jobs: list[Any]) -> tuple[list[list[Paper]], bool]:
    """Each job's papers, and whether any job answered."""
    found: list[list[Paper]] = []
    ok = False
    for job in jobs:
        try:
            found.append(job.result())
            ok = True
        except (httpx2.HTTPError, SummonError, ValueError):
            pass
    return found, ok


# --------------------------------------------------------------------------- queries from the model

QUERY_PROMPT = """Write up to 3 search queries for finding research papers (arXiv) that \
answer the question below. Each query is 2 to 5 keywords, the technical terms researchers \
put in titles and abstracts; expand vague words into those terms. One query per line, \
nothing else.

Question: {question}"""


def model_queries(client: Any, model: str, question: str) -> list[str]:
    """Ask the deployed model to turn the question into search queries. Best effort:
    an empty list on any failure, and the question's keywords are used instead."""
    import openai

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": QUERY_PROMPT.format(question=question)}],
        "temperature": 0,
        "max_tokens": 800,  # room for a model that thinks before it answers
        # Qwen3-style templates: skip the thinking, this needs no reasoning.
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "timeout": 60,
    }
    try:
        try:
            response = client.chat.completions.create(**body)
        except openai.BadRequestError:  # a server that refuses chat_template_kwargs
            del body["extra_body"]
            response = client.chat.completions.create(**body)
        content = response.choices[0].message.content or ""
    except (openai.OpenAIError, IndexError, AttributeError):
        return []
    return parse_queries(content.rsplit("</think>", 1)[-1])


def parse_queries(text: str) -> list[str]:
    queries: list[str] = []
    for line in text.splitlines():
        q = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip("\"'`").strip()
        if not q or q.endswith(":") or len(q.split()) > 10:
            continue
        if q.lower() not in (x.lower() for x in queries):
            queries.append(q)
    return queries[:MAX_QUERIES]


# --------------------------------------------------------------------------- for the model


def document(results: Results, today: date, max_chars: int | None = None) -> tuple[str, int]:
    """The papers as text for the model, trimmed to ``max_chars``, and how many fit."""
    blocks: list[str] = []
    used = 0
    for i, p in enumerate(results.papers, 1):
        facts = [p.byline, p.published]
        if p.venue:
            facts.append(p.venue)
        if p.citations is not None:
            facts.append(f"{p.citations} citations")
        abstract = p.abstract
        if len(abstract) > ABSTRACT_CHARS:
            abstract = abstract[:ABSTRACT_CHARS].rsplit(" ", 1)[0] + " ..."
        block = (
            f"[{i}] {p.title}\n{' · '.join(f for f in facts if f)}\n{p.url}\n"
            f"Abstract: {abstract or '(none)'}"
        )
        if max_chars is not None and used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    header = f"Papers found on {today.isoformat()} for: {results.query}"
    return "\n\n".join([header, *blocks]), len(blocks)


def instruction(question: str, today: date) -> str:
    return (
        f"{question.strip()}\n\n"
        f"Answer using the papers above, which were looked up just now (today is "
        f"{today.isoformat()}), not only what you remember. Cite them as [1], [2] and so on. "
        "If they do not cover the question, say so."
    )
