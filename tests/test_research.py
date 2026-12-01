"""/research: arXiv and Semantic Scholar lookups, merged and handed to the model."""

import io
from datetime import date
from typing import Any

import httpx2
import pytest
from chat_fakes import FakeServer, sse
from rich.console import Console

from summon.chat import research
from summon.chat.repl import ChatApp, parse_research
from summon.chat.research import Paper, Results
from summon.chat.session import ChatSession
from summon.core import secrets
from summon.core.errors import SummonError
from summon.core.secrets import Secret

TODAY = date(2026, 12, 1)

ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2611.01234v2</id>
    <published>2026-11-20T10:00:00Z</published>
    <title>Sparse Autoencoders
      Find Circuits</title>
    <summary>  We find circuits
      with SAEs. </summary>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2610.05555v1</id>
    <published>2026-10-02T10:00:00Z</published>
    <title>Probing Is Not Enough</title>
    <summary>Probes mislead.</summary>
    <author><name>Grace Hopper</name></author>
    <arxiv:journal_ref>NeurIPS 2026</arxiv:journal_ref>
  </entry>
</feed>"""

S2_BODY: dict[str, Any] = {
    "data": [
        {
            "title": "Sparse autoencoders find circuits",
            "abstract": None,
            "publicationDate": "2026-11-20",
            "year": 2026,
            "authors": [{"name": "Ada Lovelace"}],
            "url": "https://www.semanticscholar.org/paper/abc",
            "citationCount": 7,
            "venue": "arXiv.org",
            "externalIds": {"ArXiv": "2611.01234"},
        },
        {
            "title": "Attribution Graphs at Scale",
            "abstract": "We trace graphs.",
            "publicationDate": None,
            "year": 2026,
            "authors": [{"name": "A"}, {"name": "B"}, {"name": "C"}, {"name": "D"}],
            "url": "https://www.semanticscholar.org/paper/def",
            "citationCount": 40,
            "venue": "ICML",
            "externalIds": {},
        },
    ]
}


def transport(s2_status: int = 200, arxiv_status: int = 200) -> tuple[httpx2.Client, list[Any]]:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if "arxiv" in request.url.host:
            return httpx2.Response(arxiv_status, text=ARXIV_XML)
        if s2_status != 200:
            return httpx2.Response(s2_status, json={"message": "Too Many Requests"})
        return httpx2.Response(200, json=S2_BODY)

    return httpx2.Client(transport=httpx2.MockTransport(handler)), seen


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(research.time, "sleep", lambda _: None)


# --------------------------------------------------------------------------- query


def test_request_words_are_dropped_from_the_topic() -> None:
    assert research.topic_text("what are the latest research papers in interpretability?") == (
        "interpretability"
    )
    assert research.topic_text('new work on "sparse autoencoders" for LLMs') == (
        '"sparse autoencoders" LLMs'
    )


def test_arxiv_query_needs_every_term_and_can_limit_dates() -> None:
    q = research.arxiv_query('"sparse autoencoders" vision', since=date(2025, 12, 1))
    assert q == (
        '(ti:"sparse autoencoders" OR abs:"sparse autoencoders") AND (ti:vision OR abs:vision)'
        " AND submittedDate:[202512010000 TO 299912312359]"
    )
    with pytest.raises(SummonError, match="What should"):
        research.arxiv_query("latest papers")


# --------------------------------------------------------------------------- parsing


def test_arxiv_entries_parse_with_clean_text_and_ids() -> None:
    papers = research.parse_arxiv(ARXIV_XML)
    first = papers[0]
    assert first.title == "Sparse Autoencoders Find Circuits"
    assert first.abstract == "We find circuits with SAEs."
    assert first.arxiv_id == "2611.01234" and first.url == "https://arxiv.org/abs/2611.01234"
    assert first.published == "2026-11-20" and first.authors == ("Ada Lovelace", "Alan Turing")
    assert papers[1].venue == "NeurIPS 2026"


def test_semantic_scholar_results_parse() -> None:
    papers = research.parse_s2(S2_BODY)
    assert papers[0].url == "https://arxiv.org/abs/2611.01234" and papers[0].citations == 7
    assert papers[1].published == "2026" and papers[1].byline == "A, B, C, et al."


def test_a_paper_found_by_both_is_merged() -> None:
    merged = research.merge([research.parse_arxiv(ARXIV_XML), research.parse_s2(S2_BODY)])
    assert len(merged) == 3
    sae = merged[0]
    assert sae.abstract == "We find circuits with SAEs."  # from arXiv
    assert sae.citations == 7  # from Semantic Scholar
    assert sae.sources == ("arXiv", "Semantic Scholar")


def test_ranking_keeps_the_most_relevant_and_shows_them_newest_first() -> None:
    def paper(title: str, published: str, cites: int | None) -> Paper:
        return Paper(title, (), published, "", "", citations=cites)

    relevant = [
        paper("a", "2026-01-01", 1),
        paper("b", "2026-06-01", 50),
        paper("c", "2026-11-01", 3),
    ]
    assert [p.title for p in research.rank(relevant, "recent", 2)] == ["b", "a"]
    assert [p.title for p in research.rank(relevant, "cited", 2)] == ["b", "c"]


# --------------------------------------------------------------------------- search


def test_search_asks_both_and_merges() -> None:
    client, seen = transport()
    results = research.search("latest SAE papers", client=client, today=TODAY, s2_key="k")
    assert results.query == "SAE" and results.notes == []
    assert len(results.papers) == 3
    s2 = next(r for r in seen if "semanticscholar" in r.url.host)
    assert s2.headers["x-api-key"] == "k"
    assert s2.url.params["publicationDateOrYear"] == "2025-12-01:"
    arxiv = next(r for r in seen if "arxiv" in r.url.host)
    assert "submittedDate:[20251201" in arxiv.url.params["search_query"]


def test_a_rate_limited_semantic_scholar_falls_back_to_arxiv() -> None:
    client, seen = transport(s2_status=429)
    results = research.search("SAE", client=client, today=TODAY)
    assert [p.sources for p in results.papers] == [("arXiv",), ("arXiv",)]
    assert "/research key" in results.notes[0]
    assert sum("semanticscholar" in r.url.host for r in seen) == 2  # one retry, no more


def test_cited_searches_all_years() -> None:
    client, seen = transport()
    research.search("SAE", sort="cited", client=client, today=TODAY)
    s2 = next(r for r in seen if "semanticscholar" in r.url.host)
    assert "publicationDateOrYear" not in s2.url.params
    arxiv = next(r for r in seen if "arxiv" in r.url.host)
    assert "submittedDate" not in arxiv.url.params["search_query"]


def test_both_sources_down_is_an_error() -> None:
    client, _ = transport(s2_status=500, arxiv_status=503)
    with pytest.raises(SummonError, match="Neither"):
        research.search("SAE", client=client, today=TODAY)


def test_document_numbers_papers_and_stops_at_the_budget() -> None:
    papers = research.merge([research.parse_arxiv(ARXIV_XML), research.parse_s2(S2_BODY)])
    results = Results("SAE", papers, [])
    doc, shown = research.document(results, TODAY)
    assert shown == 3 and doc.startswith("Papers found on 2026-12-01 for: SAE")
    assert "[1] Sparse Autoencoders Find Circuits\nAda Lovelace, Alan Turing · 2026-11-20" in doc
    assert "7 citations" in doc
    _, shown = research.document(results, TODAY, max_chars=10)
    assert shown == 1  # always at least one


# --------------------------------------------------------------------------- the command


def test_parse_research_flags() -> None:
    assert parse_research("--cited --n 5 mechanistic interpretability") == (
        "mechanistic interpretability",
        "cited",
        5,
    )
    assert parse_research("SAEs") == ("SAEs", "recent", research.DEFAULT_PAPERS)
    with pytest.raises(SummonError, match="Usage"):
        parse_research("--cited")


def completion(content: str) -> Any:
    """A non-streamed chat completion (the query-writing call)."""
    body = {
        "id": "q",
        "object": "chat.completion",
        "created": 0,
        "model": "Qwen/Q",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
    return lambda _: httpx2.Response(200, json=body)


def make_chat(replies: list[Any]) -> tuple[ChatApp, FakeServer, io.StringIO]:
    buf = io.StringIO()
    server = FakeServer(replies)
    session = ChatSession(client=server.client(), model="Qwen/Q", context=8192, persist=False)
    return ChatApp(Console(file=buf, width=120, color_system=None), session), server, buf


def test_research_lists_papers_and_sends_them_with_the_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    papers = research.merge([research.parse_arxiv(ARXIV_XML), research.parse_s2(S2_BODY)])
    calls: list[dict[str, Any]] = []

    def fake_search(question: str, **kw: Any) -> Results:
        calls.append({"question": question, **kw})
        return Results("SAE", papers, ["Semantic Scholar is busy; arXiv results only."])

    monkeypatch.setattr(research, "search", fake_search)
    secrets.put(Secret.S2_API_KEY, "s2-key")
    chat, server, out = make_chat(
        [completion("1. sparse autoencoders\n- SAE circuits"), sse(["SAEs find circuits [1]."])]
    )
    chat.handle("/research --n 3 latest SAE papers")

    asked = server.requests[0]
    assert "latest SAE papers" in asked["messages"][0]["content"] and not asked.get("stream")
    assert asked["chat_template_kwargs"] == {"enable_thinking": False}
    assert calls == [
        {
            "question": "latest SAE papers",
            "n": 3,
            "sort": "recent",
            "s2_key": "s2-key",
            "queries": ["sparse autoencoders", "SAE circuits"],
        }
    ]
    text = out.getvalue()
    assert "for: sparse autoencoders · SAE circuits" in text
    assert "[1] 2026-11-20 Sparse Autoencoders Find Circuits · 7 citations" in text
    assert "busy" in text and "SAEs find circuits [1]." in text
    sent = server.requests[1]["messages"][-1]["content"]
    assert sent.startswith('<document name="research: SAE">\nPapers found on')
    assert "latest SAE papers\n\nAnswer using the papers above" in sent
    assert "Cite them as [1]" in sent


def test_research_key_is_stored_in_the_keyring() -> None:
    chat, _, out = make_chat([])
    chat.ask_secret = lambda _: "my-s2-key"
    chat.handle("/research key")
    assert secrets.get(Secret.S2_API_KEY) == "my-s2-key"
    chat.ask_secret = lambda _: "none"
    chat.handle("/research key")
    assert secrets.get(Secret.S2_API_KEY) is None
    assert "semanticscholar.org" in out.getvalue()


def test_without_model_queries_the_question_keywords_are_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        research, "search", lambda q, **kw: calls.append(kw) or Results("x", [], [])
    )
    chat, _, out = make_chat([lambda _: httpx2.Response(500, json={"message": "down"})])
    with pytest.raises(SummonError, match="No papers"):
        chat.research_message("is there any library similar to sglang for robot learning")
    assert calls[0]["queries"] == []
    assert "for: library sglang robot learning" in out.getvalue()


def test_query_lines_are_cleaned() -> None:
    text = (
        'Queries:\n1. "robot learning framework"\n- embodied AI inference engine\n'
        "* VLA serving\n4. extra one"
    )
    assert research.parse_queries(text) == [
        "robot learning framework",
        "embodied AI inference engine",
        "VLA serving",
    ]


def test_model_queries_drop_reasoning_and_survive_errors() -> None:
    server = FakeServer([completion("We need queries.</think>\nrobot learning library")])
    assert research.model_queries(server.client(), "m", "q") == ["robot learning library"]

    def refuse(_: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(400, json={"message": "unknown field chat_template_kwargs"})

    server = FakeServer([refuse, completion("VLA policies")])
    assert research.model_queries(server.client(), "m", "q") == ["VLA policies"]
    assert "chat_template_kwargs" not in server.requests[1]
    assert research.model_queries(FakeServer([refuse, refuse]).client(), "m", "q") == []


def test_each_query_is_searched_and_too_few_results_loosen_the_search() -> None:
    seen: list[str] = []
    empty = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'

    def handler(request: httpx2.Request) -> httpx2.Response:
        if "semanticscholar" in request.url.host:
            return httpx2.Response(429, json={})
        q = request.url.params["search_query"]
        seen.append(q)
        return httpx2.Response(200, text=ARXIV_XML if " OR (ti:" in q else empty)

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    results = research.search(
        "ignored", client=client, today=TODAY, queries=["robot learning", "VLA serving"]
    )
    strict = [q for q in seen if " AND (ti:" in q.split(" AND submittedDate")[0]]
    loose = [q for q in seen if " OR (ti:" in q]
    assert len(strict) == 2 and len(loose) == 2
    assert results.query == "robot learning · VLA serving" and len(results.papers) == 2
