"""The full-screen app, driven through Textual's test pilot (no network, no GPUs)."""

import asyncio
import io
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from chat_fakes import FakeServer, sse
from deploy_fakes import FakeVast
from rich.console import Console
from textual.widgets import DataTable, Input, RichLog, Static

from summon.chat.repl import ChatApp
from summon.chat.session import ChatSession
from summon.core import db
from summon.core.errors import SummonError
from summon.tui import commands, screens
from summon.tui.app import SummonApp
from summon.ui import deploy_wizard

SIZE = (130, 40)


def deployment(name: str, status: str = "ready", instance_id: int | None = 5) -> db.Deployment:
    return db.insert(
        db.Deployment(
            name=name, model_id="Qwen/Qwen2.5-0.5B-Instruct", engine="vllm",
            served_name="Qwen/Qwen2.5-0.5B-Instruct", context=8192, remote_port=8000,
            status=status, created_at=db.now(), instance_id=instance_id, gpu_name="RTX 3060",
            dph=0.1,
        )
    )  # fmt: skip


def run(body: Callable[[SummonApp, Any], Awaitable[None]], **kw: Any) -> SummonApp:
    app = SummonApp(auto_init=False, background=False, **kw)

    async def main() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause()
            await body(app, pilot)

    asyncio.run(main())
    return app


def text_of(widget: Static) -> str:
    console = Console(width=120, file=io.StringIO(), record=True)
    console.print(widget.content)
    return console.export_text()


def output_lines(app: SummonApp) -> list[str]:
    return [line.text for line in app.query_one("#outlog", RichLog).lines]


# --------------------------------------------------------------------------- command line


def test_command_line_parsing() -> None:
    cmd = commands.parse(":deploy Qwen/Qwen2.5-7B-Instruct -e sglang --context 8192 --race 2")
    assert cmd.name == "deploy" and cmd.deploy is not None
    assert cmd.deploy.model == "Qwen/Qwen2.5-7B-Instruct" and cmd.deploy.engine == "sglang"
    assert cmd.deploy.context == 8192 and cmd.deploy.race == 2
    assert commands.parse("q").name == "quit" and commands.parse("wq").name == "quit"
    assert commands.parse("destroy qwen-1").target == "qwen-1"
    assert commands.parse("logs").target is None
    set_cmd = commands.parse("set chat.temperature 0.5")
    assert (set_cmd.key, set_cmd.value) == ("chat.temperature", "0.5")
    for bad in ("frobnicate", "deploy --gpus 0", "deploy --context lots", "set x", ""):
        with pytest.raises(SummonError):
            commands.parse(bad)


# --------------------------------------------------------------------------- layout


def test_sidebar_lists_deployments_and_j_k_move_the_selection() -> None:
    deployment("qwen-aaaa")
    deployment("mistral-bbbb", status=db.PAUSED)

    async def body(app: SummonApp, pilot: Any) -> None:
        table = app.query_one("#deps", DataTable)
        assert table.row_count == 2
        first = app.selected
        await pilot.press("j")
        await pilot.pause()  # let the row-highlight event arrive
        assert app.selected != first
        assert app.selected in ("qwen-aaaa", "mistral-bbbb")
        overview = text_of(app.query_one("#overview-body", Static))
        assert app.selected in overview

    run(body)


def test_empty_state_explains_what_to_do() -> None:
    async def body(app: SummonApp, pilot: Any) -> None:
        assert "Nothing running" in text_of(app.query_one("#overview-body", Static))
        assert "No Vast.ai key" in text_of(app.query_one("#account", Static))

    run(body)


def test_colon_opens_the_command_line_and_help_works() -> None:
    async def body(app: SummonApp, pilot: Any) -> None:
        await pilot.press("colon")
        box = app.query_one("#cmd", Input)
        assert box.has_class("open") and box.has_focus
        await pilot.press(*"help", "enter")
        await pilot.pause()
        assert isinstance(app.screen, screens.HelpScreen)
        await pilot.press("escape")
        assert not box.has_class("open")

    run(body)


def test_set_command_changes_a_setting() -> None:
    from summon.core import config

    async def body(app: SummonApp, pilot: Any) -> None:
        app._run_command("set deploy.idle_timeout_minutes 12")
        await pilot.pause()

    run(body)
    assert config.load().deploy.idle_timeout_minutes == 12


# --------------------------------------------------------------------------- wizards


def test_wizard_questions_become_dialogs_and_output_lands_in_the_pane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_run_deploy(console: Console, prompter: Any, client: Any, opts: Any, **kw: Any) -> None:
        console.print("[green]Step 1/4 Model[/]")
        seen["engine"] = prompter.select("Engine:", [("vLLM", "vllm"), ("SGLang", "sglang")])
        seen["ok"] = prompter.confirm("Start billing and deploy?", default=False)
        seen["model"] = opts.model

    monkeypatch.setattr(deploy_wizard, "run_deploy", fake_run_deploy)

    async def body(app: SummonApp, pilot: Any) -> None:
        app.vast = FakeVast()  # type: ignore[assignment]
        app._run_command("deploy Qwen/Qwen2.5-0.5B-Instruct")
        await pilot.pause(0.3)
        assert isinstance(app.screen, screens.SelectDialog)
        await pilot.press("down", "enter")
        await pilot.pause(0.3)
        assert isinstance(app.screen, screens.ConfirmDialog)
        await pilot.press("y")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.busy_task is None
        assert any("Step 1/4 Model" in line for line in output_lines(app))

    run(body)
    assert seen == {"engine": "sglang", "ok": True, "model": "Qwen/Qwen2.5-0.5B-Instruct"}


def test_cancelled_dialog_reports_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_deploy(console: Console, prompter: Any, *a: Any, **kw: Any) -> None:
        prompter.text("Model (search or org/repo):")

    monkeypatch.setattr(deploy_wizard, "run_deploy", fake_run_deploy)

    async def body(app: SummonApp, pilot: Any) -> None:
        app.vast = FakeVast()  # type: ignore[assignment]
        await pilot.press("d")
        await pilot.pause(0.3)
        assert isinstance(app.screen, screens.TextDialog)
        await pilot.press("escape")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert any("Cancelled." in line for line in output_lines(app))

    run(body)


def test_one_task_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    async def body(app: SummonApp, pilot: Any) -> None:
        app.vast = FakeVast()  # type: ignore[assignment]
        app.busy_task = "deploy"
        assert app._start_task("pause x") is False

    run(body)


# --------------------------------------------------------------------------- destroy & quit


def test_destroy_asks_first_and_only_destroys_on_yes() -> None:
    deployment("qwen-aaaa")
    vast = FakeVast()

    async def body(app: SummonApp, pilot: Any) -> None:
        app.vast = vast  # type: ignore[assignment]
        await pilot.press("x")
        await pilot.pause()
        assert isinstance(app.screen, screens.ConfirmDialog)
        await pilot.press("n")
        await pilot.pause()
        assert vast.destroyed == []
        await pilot.press("x")
        await pilot.pause()
        await pilot.press("y")
        await app.workers.wait_for_complete()
        await pilot.pause()

    run(body)
    assert vast.destroyed == [5]
    dep = db.get("qwen-aaaa")
    assert dep is not None and dep.status == db.DESTROYED


def test_quit_with_billing_deployments_asks_what_to_do() -> None:
    deployment("qwen-aaaa")

    async def body(app: SummonApp, pilot: Any) -> None:
        await pilot.press("q")
        await pilot.pause()
        assert isinstance(app.screen, screens.SelectDialog)
        await pilot.press("down", "down", "enter")  # Cancel
        await pilot.pause()
        assert app.is_running and not isinstance(app.screen, screens.SelectDialog)
        await pilot.press("q")
        await pilot.pause()
        await pilot.press("enter")  # Quit and keep them
        await pilot.pause()

    run(body)
    dep = db.get("qwen-aaaa")
    assert dep is not None and dep.status == "ready"  # kept, not destroyed


def test_quit_with_nothing_running_just_quits() -> None:
    async def body(app: SummonApp, pilot: Any) -> None:
        await pilot.press("q")
        await pilot.pause()
        assert not app.is_running or app._exit_renderables is not None  # exiting

    run(body)


# --------------------------------------------------------------------------- chat


class FakeTunnel:
    base_url = "http://127.0.0.1:1"

    def close(self) -> None:
        pass


def test_chat_pane_streams_replies_and_runs_chat_commands() -> None:
    dep = deployment("qwen-aaaa")
    server = FakeServer([sse(["Hel", "lo!"], usage=(10, 20))])

    async def body(app: SummonApp, pilot: Any) -> None:
        session = ChatSession(
            client=server.client(), model=dep.served_name, context=8192, persist=False
        )
        app.chat = ChatApp(app.chat_console, session)
        app.conn = type("C", (), {"dep": dep, "tunnel": FakeTunnel()})()
        box = app.query_one("#chatinput", Input)
        box.disabled = False
        app.set_tab("chat")
        box.focus()
        await pilot.press(*"hi", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert session.messages[-1] == {"role": "assistant", "content": "Hello!"}
        await pilot.press(*"/temp 0.3", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert session.temperature == 0.3
        await pilot.press(*"/exit", "enter")
        await pilot.pause()
        assert app.chat is None and box.disabled

    run(body)


def test_attach_in_the_chat_opens_a_file_picker(tmp_path: Any) -> None:
    dep = deployment("qwen-aaaa")
    doc = tmp_path / "notes.txt"
    doc.write_text("remember the milk", encoding="utf-8")
    server = FakeServer([])

    async def body(app: SummonApp, pilot: Any) -> None:
        session = ChatSession(
            client=server.client(), model=dep.served_name, context=8192, persist=False
        )
        app.chat = ChatApp(app.chat_console, session)
        app.conn = type("C", (), {"dep": dep, "tunnel": FakeTunnel()})()
        box = app.query_one("#chatinput", Input)
        box.disabled = False
        app.set_tab("chat")
        box.focus()
        await pilot.press(*"/attach", "enter")
        await pilot.pause()
        assert isinstance(app.screen, screens.FilePicker)
        app.screen.query_one("#path", Input).value = str(doc)
        app.screen.query_one("#path", Input).focus()
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert [a.name for a in app.chat.attachments] == ["notes.txt"]

    run(body)


def test_research_in_the_chat_looks_up_papers_then_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx2

    from summon.chat import research

    dep = deployment("qwen-aaaa")
    server = FakeServer([lambda _: httpx2.Response(500, json={}), sse(["See [1]."])])
    paper = research.Paper("SAEs Work", ("Ada",), "2026-11-20", "Yes.", "https://arxiv.org/abs/1")
    monkeypatch.setattr(
        research, "search", lambda question, **kw: research.Results(question, [paper], [])
    )

    async def body(app: SummonApp, pilot: Any) -> None:
        session = ChatSession(
            client=server.client(), model=dep.served_name, context=8192, persist=False
        )
        app.chat = ChatApp(app.chat_console, session)
        app.conn = type("C", (), {"dep": dep, "tunnel": FakeTunnel()})()
        box = app.query_one("#chatinput", Input)
        box.disabled = False
        app.set_tab("chat")
        box.focus()
        await pilot.press(*"/research sparse autoencoders", "enter")
        for _ in range(3):  # the search worker starts the reply worker
            await app.workers.wait_for_complete()
            await pilot.pause()
        assert session.messages[-1] == {"role": "assistant", "content": "See [1]."}
        assert "[1] SAEs Work" in server.requests[1]["messages"][-1]["content"]
        assert not app.chat.busy

    run(body)


def test_edit_in_the_chat_applies_the_reply_to_the_document(tmp_path: Any) -> None:
    dep = deployment("qwen-aaaa")
    src = tmp_path / "notes.md"
    src.write_text("Teh plan.\n", encoding="utf-8")
    edits = "<<<<<<< FIND\nTeh plan.\n=======\nThe plan.\n>>>>>>> REPLACE"
    server = FakeServer([sse([edits])])

    async def body(app: SummonApp, pilot: Any) -> None:
        session = ChatSession(
            client=server.client(), model=dep.served_name, context=8192, persist=False
        )
        app.chat = ChatApp(app.chat_console, session)
        app.conn = type("C", (), {"dep": dep, "tunnel": FakeTunnel()})()
        box = app.query_one("#chatinput", Input)
        box.disabled = False
        app.set_tab("chat")
        box.focus()
        box.value = f"/edit {src} fix the typo"
        await pilot.press("enter")
        for _ in range(3):  # the open worker starts the reply worker
            await app.workers.wait_for_complete()
            await pilot.pause()
        assert app.chat.editing is not None and app.chat.editing.text == "The plan.\n"
        await pilot.press(*"/edit", "enter")  # a document is open: no picker
        await pilot.pause()
        assert not isinstance(app.screen, screens.FilePicker)

    run(body)
