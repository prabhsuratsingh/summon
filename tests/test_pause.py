"""Pause and resume: costs across stretches, the restart command, and the GPU-taken path."""

import io
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import ScriptedPrompter
from deploy_fakes import FakeTunnel, FakeVast, instance
from rich.console import Console

from summon import billing
from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy.orchestrator import DeployError
from summon.deploy.remote import SshTarget
from summon.engines.base import ENGINE_RESTART_COMMAND, REMOTE_DIR, Phase
from summon.providers.vast.models import Offer
from summon.ui import deploy_wizard, menu, pause, tables


class StoppableVast(FakeVast):
    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.states: list[tuple[int, str]] = []

    def set_state(self, instance_id: int, state: str) -> None:
        self.states.append((instance_id, state))
        status = "running" if state == "running" else "exited"
        self.instances[instance_id] = instance(
            instance_id, actual_status=status, intended_status=state
        )


def console() -> Console:
    return Console(file=io.StringIO(), width=140)


def text(c: Console) -> str:
    assert isinstance(c.file, io.StringIO)
    return c.file.getvalue()


def ago(**kw: float) -> str:
    return (datetime.now(tz=UTC) - timedelta(**kw)).isoformat(timespec="seconds")


def ready_deployment(vast: FakeVast, **kw: Any) -> db.Deployment:
    instance_id = vast.create_instance(1, label="summon:qwen-0001")
    fields: dict[str, Any] = {
        "name": "qwen-0001", "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "engine": "vllm",
        "served_name": "Qwen/Qwen2.5-0.5B-Instruct", "context": 8192, "remote_port": 8000,
        "status": "ready", "created_at": ago(hours=1), "instance_id": instance_id,
        "dph": 0.30, "storage_dph": 0.01, "gpu_name": "RTX 3060",
    }  # fmt: skip
    fields.update(kw)
    dep = db.insert(db.Deployment(**fields))
    secrets.put_deployment_key(dep.name, "key-123")
    return dep


# --------------------------------------------------------------------------- pricing


def test_storage_price_comes_from_the_offer() -> None:
    o = Offer.model_validate(
        {"id": 1, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.1, "storage_cost": 0.15}
    )
    assert o.storage_dph(60) == pytest.approx(0.15 * 60 / 730)  # $/GB/month -> $/hr
    assert (
        Offer.model_validate(
            {"id": 1, "gpu_name": "x", "gpu_ram": 1, "dph_total": 0.1}
        ).storage_dph(60)
        is None
    )


def test_only_ready_on_demand_deployments_pause() -> None:
    vast = StoppableVast()
    dep = ready_deployment(vast)
    assert pause.pausable(dep) is None
    db.update(dep, interruptible=True)
    assert "interruptible" in (pause.pausable(dep) or "")
    db.update(dep, interruptible=False, status="loading")
    assert "only a ready deployment" in (pause.pausable(dep) or "")


# --------------------------------------------------------------------------- pause


def test_pause_stops_the_instance_and_books_the_running_cost() -> None:
    vast = StoppableVast()
    dep = ready_deployment(vast)
    vast.instances[dep.instance_id] = instance(  # type: ignore[index]
        dep.instance_id,  # type: ignore[arg-type]
        dph_total=0.30,
        start_date=(datetime.now(tz=UTC) - timedelta(hours=2)).timestamp(),
    )
    c = console()
    pause.pause_deployment(c, vast, dep, sleep=lambda s: None)  # type: ignore[arg-type]
    assert vast.states == [(dep.instance_id, "stopped")]
    stored = db.get(dep.name)
    assert stored is not None and stored.status == db.PAUSED and stored.is_active
    assert stored.cost_usd == pytest.approx(0.60, abs=0.01)  # 2 h at $0.30
    assert stored.paused_at and stored.local_port is None
    assert secrets.get_deployment_key(dep.name) == "key-123"  # kept for the resume
    assert "~$0.010/hr" in text(c) and "summon resume qwen-0001" in text(c)


def test_costs_add_up_across_pause_resume_and_destroy() -> None:
    vast = StoppableVast()
    dep = ready_deployment(vast, status=db.PAUSED, cost_usd=1.0, paused_at=ago(hours=10))
    assert billing.cost_so_far(dep, None) == pytest.approx(1.0 + 10 * 0.01, abs=1e-3)
    db.update(dep, status="ready", paused_at=None, cost_usd=1.1, running_since=ago(hours=1))
    assert billing.cost_so_far(dep, None) == pytest.approx(1.1 + 0.30, abs=1e-3)
    deploy_wizard.destroy_deployment(vast, dep)  # type: ignore[arg-type]
    assert db.get(dep.name).cost_usd == pytest.approx(1.4, abs=1e-3)  # type: ignore[union-attr]


def test_a_vanished_paused_instance_costs_only_disk() -> None:
    dep = ready_deployment(FakeVast(), status=db.PAUSED, paused_at=ago(hours=5))
    assert deploy_wizard.vanished_cost(dep) == pytest.approx(0.05, abs=1e-3)


# --------------------------------------------------------------------------- resume


class FakeOrch:
    """Records the resume steps; ``fail`` raises at wait_instance."""

    fail: DeployError | None = None
    steps: list[str] = []  # noqa: RUF012 - reset per test

    def __init__(self, client: Any, engine: Any, **kw: Any) -> None:
        FakeOrch.kwargs = kw  # type: ignore[attr-defined]

    def wait_instance(self, dep: db.Deployment) -> Any:
        FakeOrch.steps.append(f"wait:{dep.status}")
        if FakeOrch.fail is not None:
            raise FakeOrch.fail
        return instance(dep.instance_id or 0)

    def connect(self, dep: db.Deployment, inst: Any) -> SshTarget:
        FakeOrch.steps.append("connect")
        return SshTarget("1.2.3.4", 22, None, Path("kh"))

    def wait_engine(self, dep: db.Deployment, target: SshTarget, spec: Any) -> Any:
        FakeOrch.steps.append(f"engine:{spec.api_key}")
        db.update(dep, status="ready")
        return FakeTunnel(target, 8000)


def _resume(vast: FakeVast, dep: db.Deployment, answers: list[Any]) -> tuple[Any, list[str]]:
    FakeOrch.steps = []
    ssh_commands: list[str] = []

    def ssh_run(target: SshTarget, command: str, timeout: float = 30) -> Any:
        ssh_commands.append(command)
        return subprocess.CompletedProcess([], 0, "restarted\n", "")

    clock = {"t": 0.0}

    def sleep(seconds: float) -> None:
        clock["t"] += seconds

    running = pause.resume_deployment(
        console(), ScriptedPrompter(answers), vast, dep,  # type: ignore[arg-type]
        orchestrator_factory=FakeOrch, ssh_run=ssh_run,  # type: ignore[arg-type]
        sleep=sleep, clock=lambda: clock["t"],
    )  # fmt: skip
    return running, ssh_commands


def test_resume_restarts_the_engine_and_books_the_paused_time() -> None:
    vast = StoppableVast()
    dep = ready_deployment(vast, status=db.PAUSED, cost_usd=0.5, paused_at=ago(hours=2))
    FakeOrch.fail = None
    running, ssh_commands = _resume(vast, dep, [])
    assert running is not None and running.deployment.status == "ready"
    assert vast.states == [(dep.instance_id, "running")]
    assert FakeOrch.steps == ["wait:pulling_image", "connect", "engine:key-123"]
    assert ssh_commands == [ENGINE_RESTART_COMMAND]
    stored = db.get(dep.name)
    assert stored is not None and stored.paused_at is None and stored.running_since
    assert stored.cost_usd == pytest.approx(0.52, abs=1e-3)  # + 2 h of disk at $0.01
    assert FakeOrch.kwargs["timeouts"].image_s == pause.RESUME_WAIT_S  # type: ignore[attr-defined]


def test_gpu_taken_while_paused_stops_it_again_and_can_keep_it() -> None:
    vast = StoppableVast()
    dep = ready_deployment(vast, status=db.PAUSED, paused_at=ago(hours=1))
    FakeOrch.fail = DeployError("not ready after 300 s", phase=Phase.PULLING_IMAGE)
    running, ssh_commands = _resume(vast, dep, ["keep"])
    assert running is None and ssh_commands == []
    assert vast.states == [(dep.instance_id, "running"), (dep.instance_id, "stopped")]
    stored = db.get(dep.name)
    assert stored is not None and stored.status == db.PAUSED and stored.paused_at
    assert vast.destroyed == []


def test_only_paused_deployments_resume() -> None:
    dep = ready_deployment(StoppableVast())
    with pytest.raises(SummonError, match="not paused"):
        _resume(StoppableVast(), dep, [])


def test_restart_command_never_matches_itself() -> None:
    # pgrep-style self-matching would make it think the engine already runs
    assert f"{REMOTE_DIR}/run.sh" not in ENGINE_RESTART_COMMAND
    assert "summon/watchdog.sh" not in ENGINE_RESTART_COMMAND
    assert "summon/[$1]$2" in ENGINE_RESTART_COMMAND
    bash = shutil.which("bash", path=r"C:\Program Files\Git\bin") or shutil.which("bash")
    if bash is None or "System32" in bash:
        pytest.skip("no POSIX bash")
    assert subprocess.run([bash, "-n", "-c", ENGINE_RESTART_COMMAND]).returncode == 0


def test_variant_label_for_a_fresh_deploy() -> None:
    dep = ready_deployment(
        StoppableVast(), model_file="qwen-q4_k_m.gguf", served_name="Qwen/X-GGUF:Q4_K_M"
    )
    assert pause.variant_of(dep) == "Q4_K_M"


# --------------------------------------------------------------------------- end of chat


def end(vast: FakeVast, dep: db.Deployment, answers: list[Any], reason: str | None) -> None:
    deploy_wizard.end_of_session(
        console(), vast, dep, ScriptedPrompter(answers),  # type: ignore[arg-type]
        keep=False, reason=reason,
    )  # fmt: skip


def status_of(dep: db.Deployment) -> str:
    stored = db.get(dep.name)
    assert stored is not None
    return stored.status


def test_end_of_chat_offers_pause() -> None:
    vast = StoppableVast()
    dep = ready_deployment(vast)
    end(vast, dep, ["pause"], None)
    assert status_of(dep) == db.PAUSED and vast.destroyed == []


def test_idle_can_pause_instead_of_destroy() -> None:
    config.set_value("deploy.idle_action", "pause")
    vast = StoppableVast()
    dep = ready_deployment(vast)
    end(vast, dep, [], "idle")
    assert status_of(dep) == db.PAUSED and vast.destroyed == []


def test_idle_destroys_interruptible_even_when_set_to_pause() -> None:
    config.set_value("deploy.idle_action", "pause")
    vast = StoppableVast()
    dep = ready_deployment(vast, interruptible=True)
    end(vast, dep, [], "idle")
    assert status_of(dep) == db.DESTROYED


def test_menu_offers_resume_for_a_paused_deployment() -> None:
    secrets.put(secrets.Secret.VAST_API_KEY, "k" * 64)
    ready_deployment(StoppableVast(), status=db.PAUSED, paused_at=ago(minutes=5))
    labels = [label for label, _ in menu.main_items()]
    assert "Resume qwen-0001 (paused)" in labels
    assert "Manage deployments (1 active)" in labels


class SlowStart(StoppableVast):
    """Live behaviour: still "exited" (intended running) for a while after the start request."""

    def __init__(self, exited_polls: int) -> None:
        super().__init__()
        self.exited_polls = exited_polls

    def get_instance(self, instance_id: int) -> Any:
        inst = self.instances.get(instance_id)
        if inst is not None and inst.intended_status == "running" and self.exited_polls > 0:
            self.exited_polls -= 1
            return instance(
                instance_id,
                actual_status="exited",
                intended_status="running",
                status_msg="success, running vllm/vllm-openai_v0.34.0/ssh",
            )
        return inst


def test_resume_waits_out_the_exited_moment() -> None:
    """Live bug: the first poll still said exited, read as a dead host -> paused again."""
    vast = SlowStart(exited_polls=4)
    dep = ready_deployment(vast, status=db.PAUSED, paused_at=ago(minutes=5))
    FakeOrch.fail = None
    running, _ = _resume(vast, dep, [])
    assert running is not None and vast.exited_polls == 0
    assert vast.states == [(dep.instance_id, "running")]


def test_resume_that_never_starts_counts_as_gpu_taken() -> None:
    vast = SlowStart(exited_polls=10_000)
    dep = ready_deployment(vast, status=db.PAUSED, paused_at=ago(minutes=5))
    FakeOrch.fail = None
    FakeOrch.steps = []
    running, _ = _resume(vast, dep, ["keep"])
    assert running is None and FakeOrch.steps == []  # never got past waiting for the GPU
    assert vast.states[-1] == (dep.instance_id, "stopped")
    assert status_of(dep) == db.PAUSED


def test_download_fees_show_in_the_gpu_list_and_confirm() -> None:
    from deploy_fakes import details, offer

    pricey = offer(1, 100, dph=0.65, inet_down_cost=0.04)
    assert pricey.download_cost(20 * 10**9) == pytest.approx(0.80)
    assert offer(2).download_cost(20 * 10**9) == 0.0  # no rate given
    c = console()
    c.print(tables.offers_table([pricey], download_bytes=20 * 10**9))
    assert "Weights DL" in text(c) and "$0.80" in text(c)

    config.set_value("ssh.key_path", "/tmp/fake_key")
    vast = FakeVast(offers=[pricey])
    out = console()
    deploy_wizard.run_deploy(
        out, ScriptedPrompter(["vllm", 0, False]), vast,  # type: ignore[arg-type]
        deploy_wizard.DeployOptions(model="nvidia/Big", context=4096),
        inspect=lambda repo: details(repo, weights_bytes=20 * 10**9), smoke=False,
    )  # fmt: skip
    assert "Downloading the weights (20.0 GB) costs ~$0.80 on this host" in text(out)
