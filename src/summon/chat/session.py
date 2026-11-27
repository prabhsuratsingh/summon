"""One conversation with a deployed model over its OpenAI-compatible API.

The full history is sent each turn (engines are stateless; vLLM's prefix cache makes
resending cheap). Replies stream; Ctrl+C stops a reply and keeps what arrived.
Reasoning models' thinking (``<think>`` tags or a ``reasoning_content`` field) is
reported separately and not sent back in later turns.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import openai
from openai import OpenAI

from summon.chat import history
from summon.core.errors import ServiceError

MATH_HINT = "Write math in LaTeX using $...$ for inline and $$...$$ for display."
CHARS_PER_TOKEN = 3.5  # rough estimate until the server reports real counts
MIN_REPLY_TOKENS = 64

EventKind = Literal["text", "think"]
OnEvent = Callable[[EventKind, str], None]


@dataclass
class TurnStats:
    ttft_s: float | None = None  # time to first token
    total_s: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    interrupted: bool = False
    finish_reason: str | None = None

    @property
    def tokens_per_second(self) -> float | None:
        if not self.completion_tokens or self.ttft_s is None or self.completion_tokens < 16:
            return None  # too few tokens for a meaningful rate
        gen = self.total_s - self.ttft_s
        return self.completion_tokens / gen if gen > 0 else None


class ThinkSplitter:
    """Separates ``<think>…</think>`` from the answer, even when tags span chunks."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.thinking = False
        self._pending = ""
        self._started = False  # only a leading <think> counts

    def feed(self, text: str) -> list[tuple[EventKind, str]]:
        data = self._pending + text
        self._pending = ""
        out: list[tuple[EventKind, str]] = []
        while data:
            if not self._started:
                stripped = data.lstrip()
                if self.OPEN.startswith(stripped) and len(stripped) < len(self.OPEN):
                    self._pending = data  # might still become "<think>"
                    return out
                self._started = True
                if stripped.startswith(self.OPEN):
                    self.thinking = True
                    data = stripped[len(self.OPEN) :]
                    continue
            if self.thinking:
                idx = data.find(self.CLOSE)
                if idx == -1:
                    keep = _partial_suffix(data, self.CLOSE)
                    if data[: len(data) - keep]:
                        out.append(("think", data[: len(data) - keep]))
                    self._pending = data[len(data) - keep :]
                    return out
                if idx:
                    out.append(("think", data[:idx]))
                self.thinking = False
                data = data[idx + len(self.CLOSE) :].lstrip("\n")
                continue
            out.append(("text", data))
            break
        return out

    def flush(self) -> list[tuple[EventKind, str]]:
        rest, self._pending = self._pending, ""
        if not rest:
            return []
        return [("think" if self.thinking else "text", rest)]


def _partial_suffix(text: str, tag: str) -> int:
    """Length of the longest suffix of ``text`` that is a prefix of ``tag``."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


@dataclass
class ChatSession:
    client: OpenAI
    model: str
    context: int
    system_prompt: str | None = None
    temperature: float = 0.7
    max_tokens: int = 2048
    deployment_name: str | None = None
    persist: bool = True
    messages: list[dict[str, str]] = field(default_factory=list)
    conversation_id: int | None = None
    last: TurnStats | None = None
    _tokens_in_context: int = 0  # prompt + completion of the last turn, from the server

    def __post_init__(self) -> None:
        if not self.messages:
            self.reset(self.system_prompt)

    # ----------------------------------------------------------------------- state

    def full_system_prompt(self) -> str:
        base = (self.system_prompt or "").strip()
        return f"{base}\n\n{MATH_HINT}" if base else MATH_HINT

    def reset(self, system_prompt: str | None = None) -> None:
        """Start a new conversation (a new history entry on the first message)."""
        self.system_prompt = system_prompt
        self.messages = [{"role": "system", "content": self.full_system_prompt()}]
        self.conversation_id = None
        self.last = None
        self._tokens_in_context = 0

    def set_system_prompt(self, prompt: str | None) -> None:
        self.system_prompt = prompt
        self.messages[0] = {"role": "system", "content": self.full_system_prompt()}
        if self.conversation_id is not None and self.persist:
            history.set_system_prompt(self.conversation_id, prompt)

    def load(self, conversation_id: int) -> history.Conversation:
        conv = history.get(conversation_id)
        if conv is None:
            raise ServiceError(f"No saved conversation {conversation_id}")
        self.reset(conv.system_prompt)
        self.messages += [
            {"role": m.role, "content": m.content}
            for m in history.messages(conversation_id)
            if m.role in ("user", "assistant")
        ]
        self.conversation_id = conversation_id
        return conv

    @property
    def turns(self) -> int:
        return sum(1 for m in self.messages if m["role"] == "user")

    def estimated_tokens(self, extra: str = "") -> int:
        chars = sum(len(m["content"]) for m in self.messages) + len(extra)
        estimate = int(chars / CHARS_PER_TOKEN)
        return max(estimate, self._tokens_in_context + int(len(extra) / CHARS_PER_TOKEN))

    @property
    def tokens_in_context(self) -> int:
        return self._tokens_in_context or self.estimated_tokens()

    def near_limit(self) -> bool:
        return self.tokens_in_context + self.max_tokens > self.context

    def compact(self, target_fraction: float = 0.5) -> int:
        """Drop the oldest turns (keeping the system prompt) until history fits
        ``target_fraction`` of the context. Returns how many messages were dropped."""
        dropped = 0
        target = self.context * target_fraction
        while len(self.messages) > 3 and self._estimate_chars_tokens() > target:
            del self.messages[1]
            dropped += 1
            if len(self.messages) > 1 and self.messages[1]["role"] == "assistant":
                del self.messages[1]
                dropped += 1
        self._tokens_in_context = 0
        return dropped

    def _estimate_chars_tokens(self) -> int:
        return int(sum(len(m["content"]) for m in self.messages) / CHARS_PER_TOKEN)

    # ----------------------------------------------------------------------- turns

    def send(self, text: str, on_event: OnEvent) -> TurnStats:
        """Send a user message and stream the reply into ``on_event``."""
        room = self.context - self.estimated_tokens(text)
        if room < MIN_REPLY_TOKENS:
            raise ServiceError(
                "The conversation is too long for this model's context",
                hint="Use /compact to drop old turns, or /new to start over.",
            )
        self.messages.append({"role": "user", "content": text})
        self._save("user", text)
        try:
            stats, reply = self._stream(min(self.max_tokens, room), on_event)
        except BaseException:
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.pop()  # nothing came back; let the user retry cleanly
            raise
        if reply or stats.interrupted:
            self.messages.append({"role": "assistant", "content": reply})
            self._save("assistant", reply, stats)
        self.last = stats
        if stats.prompt_tokens is not None:
            self._tokens_in_context = stats.prompt_tokens + (stats.completion_tokens or 0)
        return stats

    def retry(self, on_event: OnEvent) -> TurnStats:
        """Regenerate the last reply."""
        if len(self.messages) < 3 or self.messages[-1]["role"] != "assistant":
            raise ServiceError("Nothing to retry yet")
        self.messages.pop()
        user = self.messages.pop()
        return self.send(user["content"], on_event)

    def _stream(self, max_tokens: int, on_event: OnEvent) -> tuple[TurnStats, str]:
        stats = TurnStats()
        splitter = ThinkSplitter()
        reply: list[str] = []
        started = time.monotonic()

        def emit(kind: EventKind, chunk: str) -> None:
            if stats.ttft_s is None:
                stats.ttft_s = time.monotonic() - started
            if kind == "text":
                reply.append(chunk)
            on_event(kind, chunk)

        try:
            stream: Any = self.client.chat.completions.create(  # type: ignore[call-overload]
                model=self.model,
                messages=self.messages,
                temperature=self.temperature,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
        except openai.APIConnectionError as exc:
            raise ServiceError("Lost the connection to the model", hint=str(exc)) from exc
        except openai.APIStatusError as exc:
            raise ServiceError(
                f"The model server returned {exc.status_code}", hint=_detail(exc)
            ) from exc
        try:
            for chunk in stream:
                if chunk.usage is not None:
                    stats.prompt_tokens = chunk.usage.prompt_tokens
                    stats.completion_tokens = chunk.usage.completion_tokens
                for choice in chunk.choices or []:
                    delta = choice.delta
                    reasoning = _reasoning(delta)
                    if reasoning:
                        emit("think", reasoning)
                    if delta.content:
                        for kind, part in splitter.feed(delta.content):
                            emit(kind, part)
                    if choice.finish_reason:
                        stats.finish_reason = choice.finish_reason
            for kind, part in splitter.flush():
                emit(kind, part)
        except KeyboardInterrupt:
            stats.interrupted = True
            stream.close()
        except openai.APIConnectionError as exc:
            if not reply:
                raise ServiceError("Lost the connection to the model", hint=str(exc)) from exc
            stats.interrupted = True
        stats.total_s = time.monotonic() - started
        return stats, "".join(reply)

    def _save(self, role: str, content: str, stats: TurnStats | None = None) -> None:
        if not self.persist:
            return
        if self.conversation_id is None:
            self.conversation_id = history.create(
                self.model, self.deployment_name, self.system_prompt
            )
        history.add_message(
            self.conversation_id,
            history.Message(
                role,
                content,
                stats.prompt_tokens if stats else None,
                stats.completion_tokens if stats else None,
            ),
        )


def _reasoning(delta: Any) -> str | None:
    extra = getattr(delta, "model_extra", None) or {}
    value = extra.get("reasoning_content") or extra.get("reasoning")
    return value if isinstance(value, str) and value else None


def _detail(exc: openai.APIStatusError) -> str:
    try:
        body = exc.response.json()
    except ValueError:
        return exc.response.text[:300]
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message", ""))[:300]
        return str(body.get("message") or body.get("detail") or body)[:300]
    return str(body)[:300]
