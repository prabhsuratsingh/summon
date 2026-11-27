"""The REPL's commands and loop, driven with scripted input lines."""

import io
from pathlib import Path

from chat_fakes import FakeServer, sse
from rich.console import Console
from typer.testing import CliRunner

from summon.chat import history
from summon.chat.repl import ChatApp, ChatContext
from summon.chat.session import ChatSession
from summon.cli import app as cli_app


def make_app(replies: list[bytes], ctx: ChatContext | None = None) -> tuple[ChatApp, io.StringIO]:
    buf = io.StringIO()
    console = Console(file=buf, width=100, color_system=None)
    session = ChatSession(client=FakeServer(replies).client(), model="Qwen/Q", context=8192)
    return ChatApp(console, session, ctx), buf


def drive(chat: ChatApp, lines: list[str]) -> None:
    script = iter(lines)

    def read() -> str:
        try:
            return next(script)
        except StopIteration:
            raise EOFError from None

    chat.run(read_line=read)


def test_chat_loop_streams_and_exits() -> None:
    chat, out = make_app([sse(["The answer is $\\sqrt{4} = 2$."], usage=(20, 9))])
    drive(chat, ["what is sqrt 4?", "/exit", "never read"])
    text = out.getvalue()
    assert "The answer is √4 = 2." in text
    assert "9 tokens" in text
    assert chat.session.turns == 1


def test_math_toggle_rerenders_last_reply() -> None:
    chat, out = make_app([sse(["Use $\\alpha$."])])
    drive(chat, ["q", "/math raw"])
    assert "Use α." in out.getvalue() and "\\alpha" in out.getvalue()
    assert chat.math == "raw"


def test_settings_commands() -> None:
    chat, out = make_app([])
    drive(chat, ["/temp 0.2", "/max 512", "/system Be terse.", "/temp 9", "/bogus"])
    assert chat.session.temperature == 0.2 and chat.session.max_tokens == 512
    assert chat.session.system_prompt == "Be terse."
    text = out.getvalue()
    assert "Usage: /temp" in text and "Unknown command /bogus" in text


def test_new_load_history_export(tmp_path: Path) -> None:
    chat, out = make_app([sse(["one"]), sse(["two"])])
    drive(chat, ["first question", "/title Mine", "/new", "second question"])
    first, second = history.list_recent()[::-1]
    assert first.title == "Mine" and second.title == "second question"
    target = tmp_path / "c.md"
    drive(chat, [f"/load {first.id}", f"/export md {target}", "/history"])
    assert chat.session.conversation_id == first.id
    assert "## Assistant" in target.read_text(encoding="utf-8")
    assert "Mine" in out.getvalue()


def test_cost_and_toolbar() -> None:
    import time

    ctx = ChatContext(
        engine="vLLM", gpu="RTX 3060", dph=0.36, started_at=time.time() - 3600, balance=lambda: 9.5
    )
    chat, out = make_app([], ctx)
    drive(chat, ["/cost"])
    assert "$0.36" in out.getvalue() and "balance $9.50" in out.getvalue()
    bar = chat.toolbar()
    assert "Q · vLLM · RTX 3060" in bar and "session $0.36" in bar and "balance $9.50" in bar


def test_double_slash_sends_literal_message() -> None:
    chat, _ = make_app([sse(["ok"])])
    drive(chat, ["//etc/hosts is a file"])
    assert chat.session.messages[1]["content"] == "/etc/hosts is a file"


def test_history_cli() -> None:
    conv = history.create("Qwen/Q", None, None)
    history.add_message(conv, history.Message("user", "hi there"))
    history.add_message(conv, history.Message("assistant", "Hello $x^2$"))
    runner = CliRunner()
    listed = runner.invoke(cli_app, ["history", "list"])
    assert listed.exit_code == 0 and "hi there" in listed.output
    shown = runner.invoke(cli_app, ["history", "show", str(conv)])
    assert "x²" in shown.output
    exported = runner.invoke(cli_app, ["history", "export", str(conv), "-f", "json"])
    assert '"role": "assistant"' in exported.output
    deleted = runner.invoke(cli_app, ["history", "delete", str(conv), "--yes"])
    assert deleted.exit_code == 0 and history.get(conv) is None


def test_prompt_keys_multiline_and_enter() -> None:
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    chat, _ = make_app([])
    with create_pipe_input() as pipe:
        read = chat._prompt_reader(pipe, DummyOutput())
        pipe.send_text('"""\rline one\rline two\r"""\r')
        assert read() == "line one\nline two"
        pipe.send_text("hello\r")
        assert read() == "hello"
        pipe.send_text("first\x1b\rsecond\r")  # Esc+Enter adds a newline
        assert read() == "first\nsecond"
