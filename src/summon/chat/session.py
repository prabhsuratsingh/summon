"""One conversation with a deployed model over its OpenAI-compatible API.

The full history is sent each turn (engines are stateless; vLLM's prefix cache makes
resending cheap). Replies stream; Ctrl+C stops a reply and keeps what arrived.
Reasoning models' thinking (``<think>`` tags or a ``reasoning_content`` field) is
reported separately and not sent back in later turns.

Three modes:

* ``chat``: the chat API; the server formats turns with the model's chat template.
* ``transcript``: for base models (no chat template). The conversation is written out as
  a script - a preamble, two example exchanges, then "User: ... / Assistant:" - and sent
  to the plain completion API, which continues it; generation stops at the next "User:".
* ``complete``: raw text completion. Each message is a new document the model continues;
  ``continue_last`` (``/more``) keeps writing the last one.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import openai
from openai import OpenAI

from summon.chat import history
from summon.chat.files import FILE_HINT
from summon.core.errors import ServiceError

MATH_HINT = "Write math in LaTeX using $...$ for inline and $$...$$ for display."
CHARS_PER_TOKEN = 3.5  # rough estimate until the server reports real counts
MIN_REPLY_TOKENS = 64
# With no /max cap: base-model modes stop here, since nothing else ends a ramble there.
BASE_REPLY_TOKENS = 2048
# Token counts are estimates until the server reports them; leave this much slack.
ROOM_MARGIN = 0.08

EventKind = Literal["text", "think"]
OnEvent = Callable[[EventKind, str], None]
ChatMode = Literal["chat", "transcript", "complete"]
MODES: tuple[ChatMode, ...] = ("chat", "transcript", "complete")

# Base models loop and wander more than chat models: a little cooler, and penalise
# repeating tokens. Applied when a session switches to transcript or complete mode.
BASE_TEMPERATURE = 0.6
BASE_FREQUENCY_PENALTY = 0.3

TRANSCRIPT_PREAMBLE = (
    "The following is a conversation between a curious user and a helpful, knowledgeable "
    "assistant. The assistant answers clearly and accurately, and writes math in LaTeX."
)
# Examples set the format and the tone; base models copy what they see.
TRANSCRIPT_EXAMPLES = (
    (
        "Hi! What can you help me with?",
        "Hello! I can answer questions, explain ideas, help with writing or code, and work "
        "through problems step by step. What would you like to talk about?",
    ),
    ("What is the capital of Australia?", "The capital of Australia is Canberra."),
)
USER, ASSISTANT = "User:", "Assistant:"
TRANSCRIPT_STOPS = ("\nUser:", "\nAssistant:")
MAX_STOPS = 4  # the OpenAI API's limit, which some engines enforce


def build_transcript(
    system_prompt: str | None, turns: list[dict[str, str]], open_reply: bool = True
) -> str:
    """A conversation as a script for a base model: preamble, example exchanges, then the
    turns. With ``open_reply`` it ends with "Assistant:" for the next reply; otherwise the
    last reply is left open to be continued."""
    parts = [(system_prompt or "").strip() or TRANSCRIPT_PREAMBLE]
    for user, reply in TRANSCRIPT_EXAMPLES:
        parts.append(f"{USER} {user}\n{ASSISTANT} {reply}")
    for m in turns:
        if m["role"] == "user":
            parts.append(f"{USER} {m['content'].strip()}")
        elif m["role"] == "assistant" and len(parts) > 1:
            parts[-1] += f"\n{ASSISTANT} {m['content'].strip()}"
    prompt = "\n\n".join(parts)
    return prompt + f"\n{ASSISTANT}" if open_reply else prompt


class NoChatTemplateError(ServiceError):
    """The server cannot use the chat API: the model has no chat template."""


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

    def __init__(self, implicit: bool = False) -> None:
        # implicit: the chat template already opened <think>, so the reply starts as
        # reasoning and only "</think>" marks where the answer begins.
        self.implicit = implicit
        self.thinking = implicit
        self.closed = False  # saw "</think>"
        self._pending = ""
        self._started = False  # only a leading <think> counts

    def answer_only(self) -> None:
        """The server separates reasoning itself (reasoning_content), so the content
        is all answer, even with a template that opens <think>."""
        if self.implicit and not self.closed:
            self.implicit = self.thinking = False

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
                if stripped.startswith(self.OPEN) and self.implicit:
                    data = stripped[len(self.OPEN) :]  # an echo of the template's tag
                    continue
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
                self.closed = True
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
    max_tokens: int | None = None  # None: as much as the context has room for
    opens_think: bool = False  # the chat template starts replies inside <think>
    think: bool = True  # False: ask the template to skip reasoning (/edit needs none)
    deployment_name: str | None = None
    persist: bool = True
    messages: list[dict[str, str]] = field(default_factory=list)
    conversation_id: int | None = None
    last: TurnStats | None = None
    mode: ChatMode = "chat"
    stop: list[str] = field(default_factory=list)  # extra stop sequences (/stop)
    frequency_penalty: float = 0.0
    on_notice: Callable[[str], None] | None = None  # e.g. "switched to transcript mode"
    _tokens_in_context: int = 0  # prompt + completion of the last turn, from the server

    def __post_init__(self) -> None:
        if not self.messages:
            self.reset(self.system_prompt)
        if self.mode != "chat":
            self.set_mode(self.mode, force=True)

    def set_mode(self, mode: ChatMode, *, force: bool = False) -> None:
        """Switch modes. Leaving chat mode applies the base-model sampling defaults."""
        if mode not in MODES:
            raise ServiceError(f"Unknown mode '{mode}'", hint="Use chat, transcript or complete.")
        was = self.mode
        self.mode = mode
        if mode != "chat" and (was == "chat" or force):
            self.temperature = min(self.temperature, BASE_TEMPERATURE)
            self.frequency_penalty = BASE_FREQUENCY_PENALTY
        elif mode == "chat" and was != "chat":
            self.frequency_penalty = 0.0

    # ----------------------------------------------------------------------- state

    def full_system_prompt(self) -> str:
        base = (self.system_prompt or "").strip()
        hints = f"{MATH_HINT}\n{FILE_HINT}"
        return f"{base}\n\n{hints}" if base else hints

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
        reserve = self.max_tokens or min(BASE_REPLY_TOKENS, self.context // 8)
        return self.tokens_in_context + reserve > self.context

    def reply_budget(self, room: int) -> int:
        """max_tokens for a reply, given ``room`` tokens left in the context."""
        room -= int(self.context * ROOM_MARGIN)
        if self.max_tokens is not None:
            return max(MIN_REPLY_TOKENS, min(self.max_tokens, room))
        if self.mode != "chat":
            room = min(room, BASE_REPLY_TOKENS)
        return max(MIN_REPLY_TOKENS, room)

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

    # ----------------------------------------------------------------------- prompts

    def transcript_prompt(self, open_reply: bool = True) -> str:
        """This conversation as a script (see :func:`build_transcript`)."""
        return build_transcript(self.system_prompt, self.messages, open_reply)

    def _stops(self) -> list[str]:
        base = list(TRANSCRIPT_STOPS) if self.mode == "transcript" else []
        return [*self.stop, *base][:MAX_STOPS]

    def _prompt(self, text: str) -> str | None:
        """What to send to the completion API for this turn (None: use the chat API)."""
        if self.mode == "transcript":
            return self.transcript_prompt()
        if self.mode == "complete":
            return text
        return None

    # ----------------------------------------------------------------------- turns

    def send(self, text: str, on_event: OnEvent) -> TurnStats:
        """Send a user message and stream the reply into ``on_event``."""
        used = int(len(text) / CHARS_PER_TOKEN) if self.mode == "complete" else None
        room = self.context - (used if used is not None else self.estimated_tokens(text))
        if room < MIN_REPLY_TOKENS:
            raise ServiceError(
                "The conversation is too long for this model's context",
                hint="Use /compact to drop old turns, or /new to start over.",
            )
        self.messages.append({"role": "user", "content": text})
        self._save("user", text)
        try:
            try:
                stats, reply = self._stream(self.reply_budget(room), on_event, self._prompt(text))
            except NoChatTemplateError:
                # Seen with vLLM: base models without a template get a 400 on the chat API.
                self.set_mode("transcript")
                if self.on_notice:
                    self.on_notice(
                        "This model has no chat template, so summon switched to transcript "
                        "mode (the conversation is sent as a script). /mode chat switches back."
                    )
                stats, reply = self._stream(self.reply_budget(room), on_event, self._prompt(text))
        except BaseException:
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.pop()  # nothing came back; let the user retry cleanly
            raise
        if self.mode == "transcript":
            reply = reply.rstrip()  # the stop sequence leaves the newline before "User:"
        if reply or stats.interrupted:
            self.messages.append({"role": "assistant", "content": reply})
            self._save("assistant", reply, stats)
        self.last = stats
        if stats.prompt_tokens is not None:
            # The visible reply only: hidden reasoning is not kept in the conversation.
            self._tokens_in_context = stats.prompt_tokens + int(len(reply) / CHARS_PER_TOKEN)
        return stats

    def continue_last(self, on_event: OnEvent) -> TurnStats:
        """Keep writing the last reply (``/more``), e.g. after it hit the reply limit."""
        if len(self.messages) < 3 or self.messages[-1]["role"] != "assistant":
            raise ServiceError("Nothing to continue yet")
        last = self.messages[-1]
        prompt: str | None
        if self.mode == "chat":
            prompt = None  # the chat API, continuing the final assistant message
            used = self.estimated_tokens()
        elif self.mode == "complete":
            prompt = self.messages[-2]["content"] + last["content"]
            used = int(len(prompt) / CHARS_PER_TOKEN)
        else:
            prompt = self.transcript_prompt(open_reply=False)
            used = self.estimated_tokens()
        room = self.context - used
        if room < MIN_REPLY_TOKENS:
            raise ServiceError("No room left in the context to continue", hint="Use /new.")
        stats, more = self._stream(
            self.reply_budget(room), on_event, prompt, lstrip=False, resume=self.mode == "chat"
        )
        last["content"] += more
        if more:
            self._save("assistant", more, stats)
        self.last = stats
        if stats.prompt_tokens is not None:
            self._tokens_in_context = stats.prompt_tokens + int(len(more) / CHARS_PER_TOKEN)
        return stats

    def record_turn(self, user: str, assistant: str) -> None:
        """Add a turn that happened outside the chat API (a long /edit) to the
        conversation, so the model and the saved history know about it."""
        for role, content in (("user", user), ("assistant", assistant)):
            self.messages.append({"role": role, "content": content})
            self._save(role, content)

    def complete_once(self, content: str, max_tokens: int) -> tuple[str, str | None]:
        """One request outside the conversation, not streamed and without reasoning:
        (reply, finish_reason). Used to edit the parts of a long document at once."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": min(self.temperature, 0.3),  # edits, not creative writing
            "max_tokens": max_tokens,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        try:
            response = self._create(self.client.chat.completions, body)
        except openai.APIConnectionError as exc:
            raise ServiceError("Lost the connection to the model", hint=str(exc)) from exc
        except openai.APIStatusError as exc:
            raise ServiceError(
                f"The model server returned {exc.status_code}", hint=_detail(exc)
            ) from exc
        choice = response.choices[0] if response.choices else None
        text = (choice.message.content or "") if choice else ""
        return text.rsplit("</think>", 1)[-1].lstrip("\n"), choice.finish_reason if choice else None

    def retry(self, on_event: OnEvent) -> TurnStats:
        """Regenerate the last reply."""
        if len(self.messages) < 3 or self.messages[-1]["role"] != "assistant":
            raise ServiceError("Nothing to retry yet")
        self.messages.pop()
        user = self.messages.pop()
        return self.send(user["content"], on_event)

    def _stream(
        self,
        max_tokens: int,
        on_event: OnEvent,
        prompt: str | None = None,
        lstrip: bool = True,
        resume: bool = False,
    ) -> tuple[TurnStats, str]:
        """Stream a reply: the chat API, or the completion API when ``prompt`` is given.
        ``resume``: the chat API continues the final assistant message instead of
        starting a new one (vLLM and SGLang need the flags; llama.cpp and Ollama
        continue a trailing assistant message on their own)."""
        stats = TurnStats()
        splitter = ThinkSplitter(implicit=self.opens_think and prompt is None and self.think)
        reply: list[str] = []
        thought: list[str] = []
        started = time.monotonic()

        def emit(kind: EventKind, chunk: str) -> None:
            if kind == "text" and lstrip and self.mode == "transcript" and not reply:
                chunk = chunk.lstrip()  # "Assistant:" is followed by a space
                if not chunk:
                    return
            if stats.ttft_s is None:
                stats.ttft_s = time.monotonic() - started
            if kind == "text":
                reply.append(chunk)
            else:
                thought.append(chunk)
            on_event(kind, chunk)

        common: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.frequency_penalty:
            common["frequency_penalty"] = self.frequency_penalty
        stops = self._stops() if prompt is not None else self.stop[:MAX_STOPS]
        if stops:
            common["stop"] = stops
        api: Any = self.client.chat.completions if prompt is None else self.client.completions
        if prompt is None:
            common["messages"] = self.messages
            if resume:
                common["extra_body"] = {
                    "continue_final_message": True,
                    "add_generation_prompt": False,
                }
            elif not self.think:
                common["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        else:
            common["prompt"] = prompt
        try:
            stream: Any = self._create(api, common)
        except openai.APIConnectionError as exc:
            raise ServiceError("Lost the connection to the model", hint=str(exc)) from exc
        except openai.APIStatusError as exc:
            detail = _detail(exc)
            if resume and exc.status_code == 400:
                raise ServiceError(
                    "This server cannot continue a chat reply", hint="Ask the model to go on."
                ) from exc
            if (
                prompt is None
                and exc.status_code == 400
                and "chat template" in detail.lower().replace("_", " ")
            ):
                raise NoChatTemplateError("The model has no chat template", hint=detail) from exc
            raise ServiceError(f"The model server returned {exc.status_code}", hint=detail) from exc
        try:
            for chunk in stream:
                if chunk.usage is not None:
                    stats.prompt_tokens = chunk.usage.prompt_tokens
                    stats.completion_tokens = chunk.usage.completion_tokens
                for choice in chunk.choices or []:
                    if prompt is not None:  # completion API: plain text
                        if choice.text:
                            for kind, part in splitter.feed(choice.text):
                                emit(kind, part)
                    else:
                        delta = choice.delta
                        reasoning = _reasoning(delta)
                        if reasoning:
                            splitter.answer_only()
                            emit("think", reasoning)
                        if delta.content:
                            for kind, part in splitter.feed(delta.content):
                                emit(kind, part)
                    if choice.finish_reason:
                        stats.finish_reason = choice.finish_reason
            for kind, part in splitter.flush():
                emit(kind, part)
            if splitter.implicit and not splitter.closed and not reply and thought:
                # No "</think>" after all (thinking was off): it was the answer.
                emit("text", "".join(thought))
        except KeyboardInterrupt:
            stats.interrupted = True
            stream.close()
        except openai.APIConnectionError as exc:
            if not reply:
                raise ServiceError("Lost the connection to the model", hint=str(exc)) from exc
            stats.interrupted = True
        stats.total_s = time.monotonic() - started
        text = "".join(reply)
        if prompt is None and not splitter.closed and "</think>" in text:
            # The template opened <think> and we did not know: the reply so far was
            # reasoning. Keep only the answer, and hide reasoning from now on.
            text = text.split("</think>", 1)[1].lstrip("\n")
            if not self.opens_think:
                self.opens_think = True
                if self.on_notice:
                    self.on_notice(
                        "That reply began with the model's reasoning. summon removed it "
                        "from the conversation and hides it from now on."
                    )
        return stats, text

    @staticmethod
    def _create(api: Any, common: dict[str, Any]) -> Any:
        """Start the request. If the server says prompt + reply would overflow the
        context (our token count is an estimate), retry with a smaller reply."""
        while True:
            try:
                return api.create(**common)
            except openai.APIStatusError as exc:
                kwargs = common.get("extra_body", {})
                refused = exc.status_code == 400 and not _overflow(_detail(exc))
                if refused and "chat_template_kwargs" in kwargs:
                    # A server that does not take chat_template_kwargs: ask without it.
                    common["extra_body"] = {
                        k: v for k, v in kwargs.items() if k != "chat_template_kwargs"
                    }
                    continue
                smaller = common["max_tokens"] // 2
                if not (
                    exc.status_code == 400
                    and _overflow(_detail(exc))
                    and smaller >= MIN_REPLY_TOKENS
                ):
                    raise
                common["max_tokens"] = smaller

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


def _overflow(detail: str) -> bool:
    """A 400 saying the prompt plus max_tokens is longer than the model's context."""
    text = detail.lower()
    return "context length" in text or "context window" in text or "maximum context" in text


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
