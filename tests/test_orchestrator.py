"""The deploy state machine against fake Vast, SSH, tunnel and HTTP."""

from typing import Any

import httpx
import pytest
from deploy_fakes import FakeSsh, FakeTunnel, FakeVast, new_deployment, offer, status

from summon.core import db
from summon.deploy.orchestrator import DeployError, Orchestrator, Timeouts
from summon.engines.base import DeploySpec, Phase
from summon.engines.vllm import VllmEngine

SPEC = DeploySpec(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct",
    served_name="Qwen/Qwen2.5-0.5B-Instruct",
    context=8192,
    num_gpus=1,
    api_key="secret-key",
)


def engine_api(ready_after: int = 0) -> httpx.MockTransport:
    """/health and /v1/models; not ready for the first ``ready_after`` health checks."""
    calls = {"health": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            calls["health"] += 1
            return httpx.Response(200 if calls["health"] > ready_after else 503)
        if request.url.path == "/v1/models":
            if request.headers.get("authorization") != "Bearer secret-key":
                return httpx.Response(401)
            return httpx.Response(200, json={"data": [{"id": SPEC.served_name}]})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def make(
    vast: FakeVast, ssh: FakeSsh, ready_after: int = 0, **kw: Any
) -> tuple[Orchestrator, list[tuple[Phase, str]]]:
    seen: list[tuple[Phase, str]] = []
    clock = Clock()
    FakeTunnel.instances.clear()
    orch = Orchestrator(
        vast,  # type: ignore[arg-type]
        VllmEngine(),
        key_path=None,
        progress=lambda p, d: seen.append((p, d)),
        http=httpx.Client(transport=engine_api(ready_after)),
        ssh_run=ssh,
        tunnel_factory=FakeTunnel,  # type: ignore[arg-type]
        sleep=clock.sleep,
        clock=clock,
        timeouts=kw.get("timeouts") or Timeouts(),
    )
    return orch, seen


def test_happy_path_reaches_ready() -> None:
    vast = FakeVast()
    ssh = FakeSsh(
        [
            status("INFO Starting to load model Qwen/Qwen2.5-0.5B-Instruct"),
            status("Loading safetensors checkpoint shards: 100%"),
            status("INFO: Application startup complete."),
        ]
    )
    orch, seen = make(vast, ssh, ready_after=2)
    dep = new_deployment()
    running = orch.run(dep, SPEC, offer(7, machine_id=70), disk_gib=40)

    created = vast.created[0]
    assert created["offer_id"] == 7 and created["label"] == "summon:qwen-0001"
    assert created["image"] == VllmEngine.image and created["runtype"] == "ssh_direct"
    assert "vllm serve" in created["onstart"]
    phases = [p for p, _ in seen]
    assert phases.index(Phase.CREATING) < phases.index(Phase.PULLING_IMAGE)
    assert phases.index(Phase.CONNECTING) < phases.index(Phase.DOWNLOADING)
    assert phases.index(Phase.LOADING) < phases.index(Phase.READY)
    # direct route first
    assert ssh.commands[0] == ("1.2.3.4", "echo ok")
    assert running.target.host == "1.2.3.4" and running.target.port == 40022

    stored = db.get("qwen-0001")
    assert stored is not None
    assert stored.status == "ready" and stored.instance_id == created["id"]
    assert stored.machine_id == 70 and stored.local_port == 18000 and stored.ready_at
    assert not FakeTunnel.instances[0].closed


def test_phases_never_go_backwards() -> None:
    vast = FakeVast()
    ssh = FakeSsh([status("Loading safetensors checkpoint shards"), status("Downloading x")])
    orch, seen = make(vast, ssh, ready_after=1)
    orch.run(new_deployment(), SPEC, offer(), disk_gib=40)
    phases = [p for p, _ in seen]
    first_loading = phases.index(Phase.LOADING)
    assert Phase.DOWNLOADING not in phases[first_loading:]


def test_engine_crash_reports_reason_and_log() -> None:
    vast = FakeVast()
    ssh = FakeSsh(
        [
            status("INFO Starting to load model"),
            status("torch.OutOfMemoryError: CUDA out of memory.", exit_code=1),
        ]
    )
    orch, _ = make(vast, ssh, ready_after=99)
    with pytest.raises(DeployError) as info:
        orch.run(new_deployment(), SPEC, offer(), disk_gib=40)
    err = info.value
    assert "memory" in err.message and not err.host_problem
    assert "CUDA out of memory" in err.log_tail
    assert FakeTunnel.instances and FakeTunnel.instances[0].closed  # no leaked ssh process
    assert vast.destroyed == []  # the caller decides about destroying


def test_host_failure_is_flagged_for_retry() -> None:
    vast = FakeVast()
    vast.fail_offers.add(1)
    orch, _ = make(vast, FakeSsh([status("")]))
    with pytest.raises(DeployError) as info:
        orch.run(new_deployment(), SPEC, offer(1), disk_gib=40)
    assert info.value.host_problem and info.value.phase is Phase.PULLING_IMAGE


def test_ssh_that_never_answers_times_out() -> None:
    vast = FakeVast()
    ssh = FakeSsh([status("")], connect_failures=10_000)
    orch, _ = make(vast, ssh, timeouts=Timeouts(ssh_s=60, poll_s=5))
    with pytest.raises(DeployError) as info:
        orch.run(new_deployment(), SPEC, offer(), disk_gib=40)
    assert info.value.phase is Phase.CONNECTING and info.value.host_problem
    assert "Connection refused" in (info.value.hint or "")


def test_engine_that_never_starts() -> None:
    vast = FakeVast()
    ssh = FakeSsh([status("", exists=False)])
    orch, _ = make(vast, ssh, ready_after=10_000, timeouts=Timeouts(engine_start_s=30, poll_s=5))
    with pytest.raises(DeployError, match="never started"):
        orch.run(new_deployment(), SPEC, offer(), disk_gib=40)


def test_overall_engine_timeout() -> None:
    vast = FakeVast()
    ssh = FakeSsh([status("Downloading model.safetensors: 1%")])
    orch, _ = make(vast, ssh, ready_after=10_000, timeouts=Timeouts(engine_s=60, poll_s=5))
    with pytest.raises(DeployError, match="not ready after"):
        orch.run(new_deployment(), SPEC, offer(), disk_gib=40)
