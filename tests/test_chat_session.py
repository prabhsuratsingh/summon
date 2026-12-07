"""ChatSession against a fake streaming server: history, usage, thinking, limits."""

from typing import Any

import httpx2
import pytest
from chat_fakes import FakeServer, sse

from summon.chat import history
from summon.chat.session import MATH_HINT, ChatSession, ThinkSplitter
from summon.core.errors import ServiceError


def session(server: FakeServer, **kw: Any) -> ChatSession:
    return ChatSession(client=server.client(), model="Qwen/Q", context=4096, **kw)


def collect() -> tuple[list[tuple[str, str]], Any]:
    events: list[tuple[str, str]] = []
    return events, lambda kind, chunk: events.append((kind, chunk))


def test_turns_send_full_history_and_record_usage() -> None:
    server = FakeServer([sse(["Hi", " there"], usage=(12, 2)), sse(["Sure."], usage=(30, 1))])
    chat = session(server, system_prompt="Be brief.")
    events, on = collect()
    stats = chat.send("hello", on)
    assert "".join(c for _, c in events) == "Hi there"
    assert stats.prompt_tokens == 12 and stats.completion_tokens == 2
    assert stats.ttft_s is not None and stats.finish_reason == "stop"

    chat.send("again", on)
    sent = server.requests[1]
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]
    assert (
        sent["messages"][0]["content"].startswith("Be brief.")
        and MATH_HINT in sent["messages"][0]["content"]
    )
    assert chat.tokens_in_context == 31


def test_messages_are_persisted_and_reloadable() -> None:
    server = FakeServer([sse(["4"])])
    chat = session(server, deployment_name="dep-1")
    chat.send("2+2?", collect()[1])
    conv_id = chat.conversation_id
    assert conv_id is not None
    conv = history.get(conv_id)
    assert conv is not None and conv.title == "2+2?" and conv.message_count == 2
    assert [m.role for m in history.messages(conv_id)] == ["user", "assistant"]

    other = session(FakeServer([]))
    other.load(conv_id)
    assert [m["role"] for m in other.messages] == ["system", "user", "assistant"]
    assert other.conversation_id == conv_id


def test_reasoning_field_and_think_tags_are_separated() -> None:
    server = FakeServer(
        [
            sse(["Answer"], reasoning=["let me ", "think"]),
            sse(["<thi", "nk>hmm</th", "ink>\n\nDone"]),
        ]
    )
    chat = session(server)
    events, on = collect()
    chat.send("q1", on)
    assert ("think", "let me ") in events and events[-1] == ("text", "Answer")
    events.clear()
    chat.send("q2", on)
    assert "".join(c for k, c in events if k == "think") == "hmm"
    assert "".join(c for k, c in events if k == "text") == "Done"
    assert chat.messages[-1]["content"] == "Done"  # thinking is not sent back


def test_think_splitter_only_treats_leading_tag_as_thinking() -> None:
    splitter = ThinkSplitter()
    out = splitter.feed("Use <think> tags like this") + splitter.flush()
    assert out == [("text", "Use <think> tags like this")]


def test_server_error_keeps_history_clean() -> None:
    def bad(body: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(400, json={"error": {"message": "maximum context length is 4096"}})

    chat = session(FakeServer([bad] * 10))  # every smaller retry fails too
    with pytest.raises(ServiceError) as info:
        chat.send("hi", collect()[1])
    assert "400" in info.value.message and "maximum context" in (info.value.hint or "")
    assert [m["role"] for m in chat.messages] == ["system"]


def test_too_long_conversation_is_refused_before_sending() -> None:
    server = FakeServer([])
    chat = session(server)
    with pytest.raises(ServiceError, match="too long"):
        chat.send("x" * 20_000, collect()[1])
    assert server.requests == []


def test_compact_drops_oldest_turns_keeps_system() -> None:
    chat = session(FakeServer([]))
    for i in range(10):
        chat.messages += [
            {"role": "user", "content": f"q{i} " + "x" * 1000},
            {"role": "assistant", "content": f"a{i} " + "y" * 1000},
        ]
    dropped = chat.compact()
    assert dropped > 0 and dropped % 2 == 0
    assert chat.messages[0]["role"] == "system"
    assert chat.messages[1]["role"] == "user" and chat.messages[-1]["content"].startswith("a9")


def test_max_tokens_shrinks_to_fit_context() -> None:
    server = FakeServer([sse(["ok"])])
    chat = session(server, max_tokens=4000)
    chat.send("y" * 7000, collect()[1])  # ~2000 tokens of prompt
    assert server.requests[0]["max_tokens"] < 4000 - 1500


def test_retry_regenerates_last_reply() -> None:
    server = FakeServer([sse(["first"]), sse(["second"])])
    chat = session(server)
    chat.send("q", collect()[1])
    chat.retry(collect()[1])
    assert [m["content"] for m in chat.messages[1:]] == ["q", "second"]
    assert len(server.requests[1]["messages"]) == 2


def test_no_cap_lets_the_reply_use_the_room_left() -> None:
    server = FakeServer([sse(["ok"])])
    chat = session(server)  # max_tokens None: no cap
    chat.send("y" * 3500, collect()[1])  # ~1000 tokens of prompt
    sent = server.requests[0]["max_tokens"]
    assert 2048 < sent < 4096 - 1000


def test_context_overflow_retries_with_a_smaller_reply() -> None:
    def overflow(_: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(
            400, json={"message": "This model's maximum context length is 4096 tokens."}
        )

    server = FakeServer([overflow, sse(["ok"])])
    chat = session(server)
    stats = chat.send("hi", collect()[1])
    first, second = (r["max_tokens"] for r in server.requests)
    assert second == first // 2 and stats.finish_reason == "stop"


def test_more_continues_a_chat_reply_cut_at_the_limit() -> None:
    server = FakeServer([sse(["Part one,"], finish="length"), sse([" part two."])])
    chat = session(server)
    assert chat.send("write", collect()[1]).finish_reason == "length"
    chat.continue_last(collect()[1])
    sent = server.requests[1]
    assert sent["continue_final_message"] is True and sent["add_generation_prompt"] is False
    assert sent["messages"][-1] == {"role": "assistant", "content": "Part one,"}
    assert chat.messages[-1]["content"] == "Part one, part two."


def test_template_that_opens_think_hides_the_reasoning() -> None:
    server = FakeServer([sse(["We need to greet.", "</th", "ink>\n\nHello!"])])
    chat = session(server, opens_think=True)
    events, on = collect()
    chat.send("hi", on)
    assert [k for k, _ in events if k == "text"] == ["text"]
    assert "".join(c for k, c in events if k == "think") == "We need to greet."
    assert chat.messages[-1]["content"] == "Hello!"


def test_opens_think_without_a_closing_tag_is_the_answer() -> None:
    chat = session(FakeServer([sse(["Just the answer."])]), opens_think=True)
    events, on = collect()
    chat.send("hi", on)
    assert ("text", "Just the answer.") in events
    assert chat.messages[-1]["content"] == "Just the answer."


def test_server_side_reasoning_wins_over_the_template_guess() -> None:
    server = FakeServer([sse(["Hello!"], reasoning=["thinking..."])])
    chat = session(server, opens_think=True)
    events, on = collect()
    chat.send("hi", on)
    assert ("text", "Hello!") in events and chat.messages[-1]["content"] == "Hello!"


def test_a_stray_closing_tag_is_learned() -> None:
    server = FakeServer([sse(["User says hi. Reply.</think>\nHi there."]), sse(["x</think>y"])])
    notices: list[str] = []
    chat = session(server, on_notice=notices.append)
    chat.send("hi", collect()[1])
    assert chat.messages[-1]["content"] == "Hi there."
    assert chat.opens_think and len(notices) == 1
    events, on = collect()
    chat.send("again", on)
    assert ("think", "x") in events and chat.messages[-1]["content"] == "y"


def test_hidden_reasoning_does_not_count_as_conversation() -> None:
    server = FakeServer([sse(["Short answer."], usage=(100, 9000), reasoning=["x" * 50])])
    chat = session(server)
    chat.send("hi", collect()[1])
    assert chat.tokens_in_context < 200  # not 9,100: the reasoning is gone


def test_think_off_asks_the_template_to_skip_reasoning() -> None:
    server = FakeServer([sse(["We think.</think>Answer"])])
    chat = session(server, opens_think=True, think=False)
    chat.send("hi", collect()[1])
    assert server.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert chat.messages[-1]["content"] == "Answer"  # a stray tag is still cleaned


def test_a_server_that_refuses_template_kwargs_is_asked_again_without() -> None:
    def refuse(_: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(400, json={"message": "Extra inputs are not permitted"})

    server = FakeServer([refuse, sse(["ok"])])
    chat = session(server, think=False)
    chat.send("hi", collect()[1])
    assert "chat_template_kwargs" not in server.requests[1]
