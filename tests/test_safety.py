"""Phase 6: credits, budget guards, cost records, idle shutdown, watchdog, cleanup paths."""

import io
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from chat_fakes import FakeServer
from conftest import ScriptedPrompter
from deploy_fakes import FakeVast, details, instance, offer
from rich.console import Console
from typer.testing import CliRunner

from summon import billing
from summon.chat.repl import ChatApp, ChatContext
from summon.chat.session import ChatSession
from summon.cli import app as cli_app
from summon.core import config, db
from summon.core.errors import SummonError
from summon.deploy import remote
from summon.deploy.orchestrator import STATUS_COMMAND, watchdog_status
from summon.deploy.remote import SshTarget
from summon.engines.base import DeploySpec, watchdog_script
from summon.engines.vllm import VllmEngine
from summon.ui import deploy_wizard
from summon.ui.deploy_wizard import DeployOptions

TARGET = SshTarget("1.2.3.4", 22, None, Path("kh"))


def console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, width=120, color_system=None), buf


# --------------------------------------------------------------------------- watchdog


def test_onstart_includes_watchdog_only_when_enabled() -> None:
    spec = DeploySpec("Q/Q", "Q/Q", 4096, 1, "key", orphan_minutes=90)
    script = VllmEngine().onstart(spec)
    assert "watchdog.sh" in script and "-gt 5400" in script
    off = VllmEngine().onstart(DeploySpec("Q/Q", "Q/Q", 4096, 1, "key"))
    assert "watchdog" not in off


def test_watchdog_uses_the_instance_key_not_the_account_key() -> None:
    script = watchdog_script(60)
    assert "CONTAINER_API_KEY" in script and "CONTAINER_ID" in script
    assert 'method="DELETE"' in script and "/api/v0/instances/" in script
    assert "/proc/1/environ" in script  # fallback when onstart lacks Vast's variables
    assert "echo no-key" in script  # reports when it cannot arm itself


def test_status_command_refreshes_heartbeat() -> None:
    assert STATUS_COMMAND.startswith("touch /workspace/summon/heartbeat")


def test_watchdog_status_parsing() -> None:
    def ok(target: SshTarget, cmd: str, timeout: float = 0) -> Any:
        return subprocess.CompletedProcess([], 0, "armed 120\n", "")

    def fail(target: SshTarget, cmd: str, timeout: float = 0) -> Any:
        return subprocess.CompletedProcess([], 255, "", "refused")

    assert watchdog_status(TARGET, ok) == "armed 120"
    assert watchdog_status(TARGET, fail) == ""


def test_heartbeat_thread_runs_command() -> None:
    calls: list[str] = []

    def fake(target: SshTarget, cmd: str, timeout: float = 0) -> Any:
        calls.append(cmd)
        return subprocess.CompletedProcess([], 0, "", "")

    with remote.Heartbeat(TARGET, "touch hb", every_s=0.05, ssh_run=fake):
        time.sleep(0.2)
    assert calls and set(calls) == {"touch hb"}


# --------------------------------------------------------------------------- billing


def test_account_burn_and_hours() -> None:
    acct = billing.Account(
        credit=10.0,
        instances=[
            instance(1, label="summon:a", dph_total=0.5),
            instance(2, label="gpubench", dph_total=1.5),
            instance(3, label="summon:b", dph_total=0.2, actual_status="exited"),
        ],
    )
    assert acct.burn == 2.0 and acct.summon_burn == 0.5
    assert acct.hours_left == 5.0
    assert [i.id for i in acct.summon] == [1, 3] and [i.id for i in acct.others] == [2]


def test_credits_command(monkeypatch: pytest.MonkeyPatch) -> None:
    vast = FakeVast(credit=4.0)
    vast.instances[1] = instance(
        1, label="gpubench", dph_total=0.683, start_date=time.time() - 7200
    )
    monkeypatch.setattr("summon.commands.credits.client_from_secrets", lambda: _ctx(vast))
    result = CliRunner().invoke(cli_app, ["credits"])
    assert result.exit_code == 0, result.output
    assert "$4.00" in result.output and "0.683" in result.output
    flat = " ".join(result.output.split())
    assert "not summon" in flat and "never destroys" in flat


def test_running_banner_names_summon_instances() -> None:
    vast = FakeVast()
    vast.instances[1] = instance(1, label="summon:qwen-1", dph_total=0.1)
    vast.instances[2] = instance(2, label="other", dph_total=0.7)
    out, buf = console()
    billing.running_banner(out, vast)  # type: ignore[arg-type]
    text = buf.getvalue()
    assert "qwen-1" in text and "other" not in text and "$0.100/hr" in text


class _ctx:
    """Context manager wrapper so a FakeVast can stand in for client_from_secrets()."""

    def __init__(self, vast: FakeVast) -> None:
        self.vast = vast

    def __enter__(self) -> FakeVast:
        return self.vast

    def __exit__(self, *exc: object) -> None:
        return None


# --------------------------------------------------------------------------- deploy guards


@pytest.fixture
def ssh_key() -> None:
    config.set_value("ssh.key_path", "/tmp/fake_key")


def test_deploy_refused_when_credit_would_not_last(ssh_key: None) -> None:
    vast = FakeVast(offers=[offer(1, 100, dph=2.0)], credit=0.3)
    out, _ = console()
    with pytest.raises(SummonError, match="would last under 15 minutes"):
        deploy_wizard.run_deploy(
            out, ScriptedPrompter([]), vast,  # type: ignore[arg-type]
            DeployOptions(model="Q/Q", yes=True, max_price=5.0),
            inspect=lambda r: details(r), smoke=False,
        )  # fmt: skip
    assert vast.created == []


def test_destroy_records_cost() -> None:
    vast = FakeVast()
    iid = vast.create_instance(1, label="summon:c-1")
    vast.instances[iid] = instance(
        iid, label="summon:c-1", dph_total=0.6, start_date=time.time() - 1800
    )
    dep = db.insert(
        db.Deployment(
            name="c-1", model_id="m", engine="vllm", served_name="m", context=4096,
            remote_port=8000, status="ready", created_at=db.now(), instance_id=iid,
        )
    )  # fmt: skip
    deploy_wizard.destroy_deployment(vast, dep)  # type: ignore[arg-type]
    stored = db.get("c-1")
    assert stored is not None and stored.status == db.DESTROYED
    assert stored.cost_usd == pytest.approx(0.3, abs=0.01)
    assert billing.spent_by_summon().total == pytest.approx(0.3, abs=0.01)


class _InterruptDuringCreate:
    """Vast creates the instance, but Ctrl+C lands before we record its id."""

    def __init__(self, client: FakeVast, engine: Any, **kw: Any) -> None:
        self.client = client

    def run(
        self, dep: db.Deployment, spec: Any, offer_: Any, disk_gib: float, spares: Any = ()
    ) -> Any:
        self.client.create_instance(offer_.id, label=dep.label)
        raise KeyboardInterrupt


def test_ctrl_c_during_create_still_destroys_the_instance(ssh_key: None) -> None:
    vast = FakeVast()
    out, _ = console()
    deploy_wizard.run_deploy(
        out, ScriptedPrompter([]), vast,  # type: ignore[arg-type]
        DeployOptions(model="Q/Q", yes=True),
        inspect=lambda r: details(r),
        orchestrator_factory=_InterruptDuringCreate,  # type: ignore[arg-type]
        smoke=False,
    )  # fmt: skip
    created = vast.created[0]["id"]
    assert vast.destroyed == [created]
    assert db.list_all()[0].instance_id == created


def test_spec_carries_orphan_timeout(ssh_key: None) -> None:
    config.set_value("deploy.orphan_timeout_minutes", "45")
    seen: list[DeploySpec] = []

    class Capture(_InterruptDuringCreate):
        def run(
            self, dep: db.Deployment, spec: Any, offer_: Any, disk_gib: float, spares: Any = ()
        ) -> Any:
            seen.append(spec)
            raise KeyboardInterrupt

    out, _ = console()
    deploy_wizard.run_deploy(
        out, ScriptedPrompter([]), FakeVast(),  # type: ignore[arg-type]
        DeployOptions(model="Q/Q", yes=True), inspect=lambda r: details(r),
        orchestrator_factory=Capture, smoke=False,  # type: ignore[arg-type]
    )  # fmt: skip
    assert seen[0].orphan_minutes == 45


# --------------------------------------------------------------------------- idle shutdown


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def idle_app(timeout_s: float, beats: list[int]) -> tuple[ChatApp, Clock]:
    clock = Clock()
    out, _ = console()
    session = ChatSession(client=FakeServer([]).client(), model="Q", context=4096, persist=False)
    ctx = ChatContext(idle_timeout_s=timeout_s, heartbeat=lambda: beats.append(1))
    return ChatApp(out, session, ctx, clock=clock), clock


def test_idle_timer_warns_then_stops() -> None:
    beats: list[int] = []
    chat, clock = idle_app(600, beats)
    chat.tick()
    assert chat.idle_warning == "" and chat.exit_reason is None and beats == [1]
    clock.t += 500  # 100 s left: inside the warning window
    chat.tick()
    assert "destroyed in 1:40" in chat.idle_warning and "⚠" in chat.toolbar()
    chat.handle("/model")  # any input resets the timer
    assert chat.idle_warning == ""
    clock.t += 601
    chat.tick()
    assert chat.exit_reason == "idle"


def test_idle_timer_paused_while_generating_and_disabled_at_zero() -> None:
    chat, clock = idle_app(60, [])
    chat.busy = True
    clock.t += 3600
    chat.tick()
    assert chat.exit_reason is None
    off, clock2 = idle_app(0, [])
    clock2.t += 10**6
    off.tick()
    assert off.exit_reason is None and off.idle_warning == ""


def test_idle_end_destroys_without_asking() -> None:
    vast = FakeVast()
    iid = vast.create_instance(1, label="summon:i-1")
    dep = db.insert(
        db.Deployment(
            name="i-1", model_id="m", engine="vllm", served_name="m", context=4096,
            remote_port=8000, status="ready", created_at=db.now(), instance_id=iid,
        )
    )  # fmt: skip
    out, buf = console()
    deploy_wizard.end_of_session(out, vast, dep, ScriptedPrompter([]), keep=False, reason="idle")  # type: ignore[arg-type]
    assert vast.destroyed == [iid] and "idle timeout" in buf.getvalue()


def test_normal_end_asks_and_keep_is_reported() -> None:
    vast = FakeVast()
    dep = db.insert(
        db.Deployment(
            name="k-1", model_id="m", engine="vllm", served_name="m", context=4096,
            remote_port=8000, status="ready", created_at=db.now(), instance_id=99,
        )
    )  # fmt: skip
    out, buf = console()
    prompter = ScriptedPrompter(["keep"])
    deploy_wizard.end_of_session(out, vast, dep, prompter, keep=False, reason=None)  # type: ignore[arg-type]
    assert vast.destroyed == [] and "keeps running and billing" in buf.getvalue()


def test_idle_stop_interrupts_a_waiting_prompt() -> None:
    import threading

    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    chat, _ = idle_app(600, [])
    outcome: list[str] = []
    with create_pipe_input() as pipe:
        read = chat._prompt_reader(pipe, DummyOutput())

        def wait_for_input() -> None:
            try:
                read()
                outcome.append("line")
            except EOFError:
                outcome.append("eof")

        worker = threading.Thread(target=wait_for_input)
        worker.start()
        for _ in range(50):  # wait until the prompt is actually running
            if getattr(chat._pt_app, "is_running", False):
                break
            time.sleep(0.05)
        chat.stop("idle")
        worker.join(timeout=5)
    assert outcome == ["eof"] and chat.exit_reason == "idle"


def test_vanished_instance_gets_a_cost_estimate() -> None:
    from datetime import UTC, datetime, timedelta

    config.set_value("deploy.orphan_timeout_minutes", "3")
    created = datetime.now(tz=UTC) - timedelta(hours=2)
    dep = db.insert(
        db.Deployment(
            name="v-1", model_id="m", engine="vllm", served_name="m", context=4096,
            remote_port=8000, status="ready", created_at=created.isoformat(), dph=0.6,
            last_activity_at=(created + timedelta(minutes=10)).isoformat(), instance_id=777,
        )
    )  # fmt: skip
    deploy_wizard.destroy_deployment(FakeVast(), dep)  # type: ignore[arg-type]
    stored = db.get("v-1")
    assert stored is not None
    # 10 min of use + 3 min timeout + 1 min watchdog interval = 14 min at $0.60/hr
    assert stored.cost_usd == pytest.approx(0.14, abs=0.01)
