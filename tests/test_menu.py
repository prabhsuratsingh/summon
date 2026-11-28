"""The main menu (plain ``summon``) and ``summon status``'s view."""

import io
from typing import Any

import pytest
import typer
from conftest import ScriptedPrompter
from rich.console import Console

from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.providers.vast.models import Instance
from summon.ui import menu, tables


def console() -> Console:
    return Console(file=io.StringIO(), width=120)


def text(c: Console) -> str:
    assert isinstance(c.file, io.StringIO)
    return c.file.getvalue()


class Recorder:
    """Fake actions that record their calls; ``fail`` makes one of them raise."""

    def __init__(self, fail: dict[str, BaseException] | None = None) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.fail = fail or {}

    def _hit(self, name: str, *args: Any) -> None:
        self.calls.append((name, *args))
        if name in self.fail:
            raise self.fail[name]

    def actions(self) -> menu.Actions:
        return menu.Actions(
            init=lambda: self._hit("init"),
            deploy=lambda: self._hit("deploy"),
            chat=lambda name: self._hit("chat", name),
            ls=lambda all_: self._hit("ls", all_),
            status=lambda name: self._hit("status", name),
            logs=lambda name, follow: self._hit("logs", name, follow),
            tunnel=lambda name: self._hit("tunnel", name),
            destroy=lambda name: self._destroy(name),
            pause=lambda name: self._hit("pause", name),
            resume=lambda name: self._hit("resume", name),
            history=lambda: self._hit("history"),
            credits=lambda: self._hit("credits"),
            config_show=lambda: self._hit("config_show"),
        )

    def _destroy(self, name: str) -> None:
        self._hit("destroy", name)
        dep = db.get(name)
        assert dep is not None
        db.update(dep, status=db.DESTROYED)


def deployment(name: str, status: str = "ready") -> db.Deployment:
    return db.insert(
        db.Deployment(
            name=name, model_id="Qwen/Qwen2.5-0.5B-Instruct", engine="vllm",
            served_name="Qwen/Qwen2.5-0.5B-Instruct", context=8192, remote_port=8000,
            status=status, created_at=db.now(), instance_id=5, gpu_name="RTX 3060", dph=0.1,
        )
    )  # fmt: skip


@pytest.fixture
def with_key() -> None:
    secrets.put(secrets.Secret.VAST_API_KEY, "k" * 64)


def labels() -> list[str]:
    return [label for label, _ in menu.main_items()]


def test_first_run_starts_with_credentials() -> None:
    items = menu.main_items()
    assert items[0] == ("Set up credentials (start here)", "init")
    assert "Credentials" not in labels() and items[-1][1] == "quit"


@pytest.mark.usefixtures("with_key")
def test_items_follow_what_is_running() -> None:
    assert labels()[0] == "Deploy a new model"
    assert not any(label.startswith(("Chat", "Manage")) for label in labels())
    deployment("qwen-aaaa")
    assert "Chat with qwen-aaaa" in labels() and "Manage deployments (1 active)" in labels()
    deployment("qwen-bbbb")
    deployment("qwen-cccc", status="downloading")
    assert "Chat with a running deployment" in labels()
    assert "Manage deployments (3 active)" in labels()
    assert labels()[-2:] == ["Credentials", "Quit"]


@pytest.mark.usefixtures("with_key")
def test_menu_runs_items_until_quit() -> None:
    rec = Recorder()
    c = console()
    menu.main_menu(c, ScriptedPrompter(["credits", "history", "deploy", "quit"]), rec.actions())
    assert rec.calls == [("credits",), ("history",), ("deploy",)]
    assert "nothing running" in text(c)


@pytest.mark.usefixtures("with_key")
def test_errors_and_cancels_return_to_the_menu() -> None:
    rec = Recorder(
        fail={
            "deploy": SummonError("No GPU offers", hint="Try a shorter --context"),
            "credits": KeyboardInterrupt(),
            "history": typer.Exit(1),
        }
    )
    c = console()
    prompter = ScriptedPrompter(["deploy", "credits", "history", "past", "quit"])
    menu.main_menu(c, prompter, rec.actions())
    out = text(c)
    assert "Error: No GPU offers" in out and "Try a shorter --context" in out
    assert "Cancelled." in out
    assert rec.calls[-1] == ("ls", True)  # still running after three failures


def test_ctrl_c_at_the_menu_quits() -> None:
    class Interrupting(ScriptedPrompter):
        def select(self, message: str, choices: Any, default: Any = None) -> Any:
            raise KeyboardInterrupt

    menu.main_menu(console(), Interrupting([]), Recorder().actions())  # returns, no traceback


@pytest.mark.usefixtures("with_key")
def test_manage_a_deployment_then_destroy_it() -> None:
    deployment("qwen-aaaa")
    rec = Recorder()
    answers = ["manage", "qwen-aaaa", "status", "follow", "destroy", "quit"]
    menu.main_menu(console(), ScriptedPrompter(answers), rec.actions())
    assert rec.calls == [
        ("ls", False),
        ("status", "qwen-aaaa"),
        ("logs", "qwen-aaaa", True),
        ("destroy", "qwen-aaaa"),  # then straight back to the main menu
    ]


@pytest.mark.usefixtures("with_key")
def test_manage_offers_chat_only_when_ready() -> None:
    deployment("qwen-aaaa", status="loading")
    prompter = ScriptedPrompter(["manage", "qwen-aaaa", "chat", "quit"])
    with pytest.raises(AssertionError, match="'chat' not in"):
        menu.main_menu(console(), prompter, Recorder().actions())


def test_settings_change_one_value() -> None:
    rec = Recorder()
    c = console()
    menu.settings_menu(c, ScriptedPrompter(["deploy.download_stall_minutes", "15"]), rec.actions())
    assert config.load().deploy.download_stall_minutes == 15
    assert rec.calls == [("config_show",)]
    menu.settings_menu(c, ScriptedPrompter(["deploy.download_stall_minutes", ""]), rec.actions())
    assert config.load().deploy.download_stall_minutes == 10  # empty resets to the default


def test_deployment_view_shows_the_essentials() -> None:
    dep = deployment("qwen-aaaa")
    inst = Instance.model_validate(
        {"id": 5, "actual_status": "running", "dph_total": 0.1, "start_date": 0}
    )
    c = console()
    c.print(tables.deployment_view(dep, inst))
    out = text(c)
    assert "qwen-aaaa" in out and "vLLM, 8,192 tokens context" in out
    assert "RTX 3060 ($0.100/hr)" in out and "Vast says running" in out
    assert "summon chat qwen-aaaa" in out


def test_commands_pick_the_only_active_deployment() -> None:
    from summon.commands.deploy import _resolve

    with pytest.raises(SummonError, match="No active deployment"):
        _resolve(None)
    deployment("qwen-aaaa")
    assert _resolve(None).name == "qwen-aaaa"
    deployment("qwen-bbbb", status=db.PAUSED)
    with pytest.raises(SummonError, match="2 active deployments") as info:
        _resolve(None)
    assert "qwen-aaaa" in (info.value.hint or "") and "qwen-bbbb" in (info.value.hint or "")
    assert _resolve(None, status=db.PAUSED).name == "qwen-bbbb"  # what `summon resume` uses
    assert _resolve("qwen-aaaa").name == "qwen-aaaa"
