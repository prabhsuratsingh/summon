"""Base models: chat-template detection, transcript and complete modes, the pre-rent check."""

import io
import json
from typing import Any

import httpx
import httpx2
from chat_fakes import FakeServer, completion_sse, sse
from conftest import ScriptedPrompter
from deploy_fakes import details
from rich.console import Console

from summon.chat.repl import ChatApp
from summon.chat.session import (
    BASE_FREQUENCY_PENALTY,
    BASE_TEMPERATURE,
    TRANSCRIPT_PREAMBLE,
    ChatSession,
    build_transcript,
)
from summon.deploy import health
from summon.hub.inspect import GgufVariant, has_chat_template, instruct_candidates
from summon.ui import deploy_wizard as w


def collect() -> tuple[list[str], Any]:
    out: list[str] = []
    return out, lambda kind, chunk: out.append(chunk)


def session(server: FakeServer, **kw: Any) -> ChatSession:
    return ChatSession(client=server.client(), model="mistralai/M", context=4096, **kw)


# --------------------------------------------------------------------------- detection


def test_instruct_candidates_follow_the_usual_naming_schemes() -> None:
    assert instruct_candidates("google/gemma-3-1b-pt") == ["google/gemma-3-1b-it"]
    assert instruct_candidates("Qwen/Qwen3-8B-Base")[:2] == [
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-8B-Instruct",
    ]
    assert instruct_candidates("mistralai/Mistral-7B-v0.1") == [
        "mistralai/Mistral-7B-Instruct-v0.1"
    ]
    assert instruct_candidates("Qwen/Qwen2.5-7B")[0] == "Qwen/Qwen2.5-7B-Instruct"
    assert instruct_candidates("TheBloke/Mistral-7B-v0.1-GGUF") == [
        "TheBloke/Mistral-7B-Instruct-v0.1-GGUF"
    ]


def tokenizer_http(config: dict[str, Any] | None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if config is None:
            return httpx.Response(401)
        return httpx.Response(200, content=json.dumps(config))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_chat_template_from_files_or_tokenizer_config() -> None:
    files = ["config.json", "tokenizer_config.json"]
    assert has_chat_template("a/b", [*files, "chat_template.jinja"], None, tokenizer_http({}))
    assert has_chat_template("a/b", files, None, tokenizer_http({"chat_template": "{{x}}"}))
    assert has_chat_template("a/b", files, None, tokenizer_http({"bos_token": "<s>"})) is False
    assert has_chat_template("a/b", files, None, tokenizer_http(None)) is None  # gated
    assert has_chat_template("a/b", ["config.json"], None, tokenizer_http({})) is None


def test_chat_mode_is_transcript_only_without_a_template() -> None:
    assert details(chat_template=False).chat_mode == "transcript"
    assert details(chat_template=None).chat_mode == "chat"  # unknown: chat, fall back at runtime
    assert details(chat_template=True, looks_base=True).chat_mode == "chat"


# --------------------------------------------------------------------------- transcript


def test_transcript_prompt_layout() -> None:
    turns = [
        {"role": "system", "content": "ignored here"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "2+2?"},
    ]
    prompt = build_transcript(None, turns)
    assert prompt.startswith(TRANSCRIPT_PREAMBLE)
    assert prompt.endswith("User: Hi\nAssistant: Hello!\n\nUser: 2+2?\nAssistant:")
    assert build_transcript("You are a pirate.", turns).startswith("You are a pirate.")
    assert build_transcript(None, turns[:3], open_reply=False).endswith("Assistant: Hello!")


def test_transcript_mode_uses_the_completion_api_with_stops_and_base_defaults() -> None:
    server = FakeServer([completion_sse([" Four", "."]), completion_sse([" Six."])])
    chat = session(server, mode="transcript")
    assert chat.temperature == BASE_TEMPERATURE
    assert chat.frequency_penalty == BASE_FREQUENCY_PENALTY
    out, on = collect()
    chat.send("2+2?", on)
    assert "".join(out) == "Four."  # leading space after "Assistant:" dropped
    sent = server.requests[0]
    assert server.paths[0] == "/v1/completions"
    assert sent["prompt"].endswith("User: 2+2?\nAssistant:")
    assert sent["stop"] == ["\nUser:", "\nAssistant:"]
    assert sent["frequency_penalty"] == BASE_FREQUENCY_PENALTY
    chat.send("3+3?", on)
    assert "User: 2+2?\nAssistant: Four.\n\nUser: 3+3?\nAssistant:" in server.requests[1]["prompt"]


def test_chat_api_without_template_switches_to_transcript_and_retries() -> None:
    def no_template(_: dict[str, Any]) -> httpx2.Response:
        message = (
            "As of transformers v4.44, default chat template is no longer allowed, so you "
            "must provide a chat template if the tokenizer does not define one."
        )
        return httpx2.Response(400, json={"error": {"message": message}})

    server = FakeServer([no_template, completion_sse([" Hello there."])])
    chat = session(server)
    notices: list[str] = []
    chat.on_notice = notices.append
    out, on = collect()
    chat.send("hi", on)
    assert chat.mode == "transcript" and "".join(out) == "Hello there."
    assert server.paths == ["/v1/chat/completions", "/v1/completions"]
    assert notices and "transcript mode" in notices[0]
    assert [m["role"] for m in chat.messages] == ["system", "user", "assistant"]


def test_complete_mode_continues_text_and_more_keeps_going() -> None:
    server = FakeServer([completion_sse([" upon a time"]), completion_sse([", there was"])])
    chat = session(server)
    chat.set_mode("complete")
    _out, on = collect()
    chat.send("Once", on)
    assert server.requests[0]["prompt"] == "Once" and "stop" not in server.requests[0]
    chat.continue_last(on)
    assert server.requests[1]["prompt"] == "Once upon a time"
    assert chat.messages[-1]["content"] == " upon a time, there was"


def test_user_stop_sequences_apply_in_every_mode() -> None:
    server = FakeServer([completion_sse(["x"]), sse(["y"])])
    chat = session(server, mode="transcript")
    chat.stop.append("###")
    chat.send("a", collect()[1])
    assert server.requests[0]["stop"][0] == "###"
    chat.set_mode("chat")
    assert chat.frequency_penalty == 0.0
    chat.send("b", collect()[1])
    assert server.requests[1]["stop"] == ["###"] and "frequency_penalty" not in server.requests[1]


def test_repl_mode_more_and_stop_commands() -> None:
    server = FakeServer([completion_sse([" a long"]), completion_sse([" story"])])
    console = Console(file=io.StringIO(), width=100)
    app = ChatApp(console, session(server))
    app.handle("/mode complete")
    app.handle("Tell me")
    app.handle("/more")
    app.handle("/stop \\n\\n")
    out = console.file.getvalue()  # type: ignore[attr-defined]
    assert "Mode: complete" in out and "temperature 0.6" in out
    assert app.session.messages[-1]["content"] == " a long story"
    assert app.session.stop == ["\n\n"]
    assert "complete mode" in app.toolbar()


def test_smoke_test_in_transcript_mode() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/completions"
        body = json.loads(request.content)
        assert body["prompt"].endswith("Assistant:") and body["stop"]
        return httpx.Response(200, json={"choices": [{"text": " I am a model."}], "usage": {}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        result = health.smoke_test(http, "http://x", api_key="k", served_name="m", transcript=True)
    assert result.reply == "I am a model."


# --------------------------------------------------------------------------- pre-rent check


def quiet() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, width=200), buf


def test_base_model_offers_the_instruct_version() -> None:
    base = details("mistralai/Mistral-7B-v0.1", chat_template=False, looks_base=True)
    instruct = details("mistralai/Mistral-7B-Instruct-v0.1", chat_template=True)
    console, buf = quiet()
    new, variant = w.check_chat_support(
        console,
        ScriptedPrompter(["instruct"]),
        base,
        None,
        w.DeployOptions(),
        inspect=lambda repo: instruct,
        exists=lambda repo: repo == "mistralai/Mistral-7B-Instruct-v0.1",
    )
    assert new is instruct and variant is None
    assert "No chat template" in buf.getvalue()


def test_keeping_the_base_model_and_yes_mode_only_note_it() -> None:
    base = details("mistralai/Mistral-7B-v0.1", chat_template=False, looks_base=True)
    exists = lambda repo: True  # noqa: E731
    console, buf = quiet()
    kept, _ = w.check_chat_support(
        console, ScriptedPrompter(["base"]), base, None, w.DeployOptions(), exists=exists
    )
    assert kept is base
    kept, _ = w.check_chat_support(
        console, ScriptedPrompter([]), base, None, w.DeployOptions(yes=True), exists=exists
    )
    assert kept is base and "deploy it with -m mistralai/Mistral-7B-Instruct-v0.1" in buf.getvalue()


def test_chat_models_are_not_questioned() -> None:
    chat = details(chat_template=True)
    calls: list[str] = []

    def exists(repo: str) -> bool:
        calls.append(repo)
        return True

    kept, _ = w.check_chat_support(
        Console(quiet=True), ScriptedPrompter([]), chat, None, w.DeployOptions(), exists=exists
    )
    assert kept is chat and calls == []


def test_gguf_switch_keeps_the_same_quantization() -> None:
    q4 = GgufVariant(label="Q4_K_M", files=("m.Q4_K_M.gguf",), size_bytes=4_000_000_000)
    base = details("TheBloke/Mistral-7B-v0.1-GGUF", fmt="gguf", chat_template=False,
                   looks_base=True, gguf_variants=[q4])  # fmt: skip
    instruct = details("TheBloke/Mistral-7B-Instruct-v0.1-GGUF", fmt="gguf",
                       chat_template=True, gguf_variants=[q4])  # fmt: skip
    new, variant = w.check_chat_support(
        Console(quiet=True), ScriptedPrompter(["instruct"]), base, q4, w.DeployOptions(),
        inspect=lambda repo: instruct, exists=lambda repo: True,
    )  # fmt: skip
    assert new is instruct and variant is not None and variant.label == "Q4_K_M"


def test_transcript_replies_lose_the_newline_before_the_next_turn() -> None:
    server = FakeServer([completion_sse([" Paris.", "\n"])])
    chat = session(server, mode="transcript")
    chat.send("Capital of France?", collect()[1])
    assert chat.messages[-1]["content"] == "Paris."


def test_templates_that_open_think_are_recognised() -> None:
    from summon.hub.inspect import opens_think

    qwen38 = (
        "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n"
        "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
        "        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- else %}\n"
        "        {{- '<think>\\n' }}\n    {%- endif %}\n{%- endif %}"
    )
    qwen3 = (
        "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n"
        "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
        "        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}"
    )
    r1 = "{% if add_generation_prompt %}{{'<\uff5cAssistant\uff5c><think>\\n'}}{% endif %}"
    assert opens_think(qwen38) and opens_think(r1)
    assert not opens_think(qwen3) and not opens_think(None)
    assert not opens_think("{{ messages }} <think> mentioned elsewhere")
