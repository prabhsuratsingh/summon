"""A fake OpenAI-compatible streaming server (httpx2 mock transport) for chat tests."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import httpx2
from openai import OpenAI


def sse(
    chunks: list[str],
    *,
    usage: tuple[int, int] | None = (10, 5),
    reasoning: list[str] | None = None,
    finish: str = "stop",
) -> bytes:
    """An SSE body streaming ``chunks`` as content deltas (and optional reasoning deltas)."""
    events: list[dict[str, Any]] = []
    for r in reasoning or []:
        events.append({"choices": [{"index": 0, "delta": {"reasoning_content": r}}]})
    for c in chunks:
        events.append({"choices": [{"index": 0, "delta": {"content": c}}]})
    events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    if usage:
        events.append(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": usage[0],
                    "completion_tokens": usage[1],
                    "total_tokens": sum(usage),
                },
            }
        )
    base = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    lines = [f"data: {json.dumps({**base, **e})}\n\n" for e in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def completion_sse(chunks: list[str], usage: tuple[int, int] = (40, 5)) -> bytes:
    """An SSE body from the plain completion API (``choices[].text``)."""
    base = {"id": "c1", "object": "text_completion", "created": 0, "model": "m"}
    events: list[dict[str, Any]] = [
        {"choices": [{"index": 0, "text": c, "finish_reason": None}]} for c in chunks
    ]
    events.append({"choices": [{"index": 0, "text": "", "finish_reason": "stop"}]})
    events.append(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": usage[0],
                "completion_tokens": usage[1],
                "total_tokens": sum(usage),
            },
        }
    )
    lines = [f"data: {json.dumps({**base, **e})}\n\n" for e in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


class FakeServer:
    """Replies with scripted SSE bodies; records each request's JSON."""

    def __init__(
        self, replies: Sequence[bytes | Callable[[dict[str, Any]], httpx2.Response]]
    ) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self.paths: list[str] = []  # /v1/chat/completions or /v1/completions

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.paths.append(request.url.path)
        reply = self.replies.pop(0)
        if callable(reply):
            return reply(body)
        return httpx2.Response(200, content=reply, headers={"content-type": "text/event-stream"})

    def client(self) -> OpenAI:
        return OpenAI(
            base_url="http://127.0.0.1:9/v1",
            api_key="k",
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(self.handler)),
        )
