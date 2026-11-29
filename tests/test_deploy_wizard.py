"""The deploy wizard end to end with fakes: cost guard, retries, cleanup, reconcile."""

import io
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest
from conftest import ScriptedPrompter
from deploy_fakes import FakeTunnel, FakeVast, details, offer
from rich.console import Console

from summon.commands.deploy import reconcile
from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy.orchestrator import DeployError, Running
from summon.deploy.remote import SshTarget
from summon.engines.base import Phase
from summon.ui import deploy_wizard
from summon.ui.deploy_wizard import DeployOptions


@pytest.fixture(autouse=True)
def ssh_key_configured() -> None:
    config.set_value("ssh.key_path", str(Path("/tmp/fake_key")))


def console() -> Console:
    return Console(file=io.StringIO(), width=120)


class FakeOrchestrator:
    """Scripted outcomes per attempt: an exception to raise, or None for READY."""

    outcomes: ClassVar[list[BaseException | None]] = []
    runs: ClassVar[list[int]] = []

    def __init__(self, client: FakeVast, engine: Any, **kw: Any) -> None:
        self.client = client
        self.engine = engine

    def run(
        self, dep: db.Deployment, spec: Any, offer_: Any, disk_gib: float, spares: Any = ()
    ) -> Running:
        instance_id = self.client.create_instance(offer_.id, label=dep.label, image="x")
        db.update(dep, instance_id=instance_id, machine_id=offer_.machine_id, dph=offer_.dph_total)
        FakeOrchestrator.runs.append(offer_.id)
        outcome = FakeOrchestrator.outcomes.pop(0)
        if outcome is not None:
            raise outcome
        db.update(dep, status="ready")
        target = SshTarget("1.2.3.4", 22, None, Path("kh"))
        return Running(dep, target, FakeTunnel(target, 8000))  # type: ignore[arg-type]


def run(
    vast: FakeVast,
    opts: DeployOptions,
    answers: list[Any] | None = None,
    outcomes: list[BaseException | None] | None = None,
) -> str:
    FakeOrchestrator.outcomes = list(outcomes or [None])
    FakeOrchestrator.runs = []
    out = console()
    deploy_wizard.run_deploy(
        out,
        ScriptedPrompter(answers or []),
        vast,  # type: ignore[arg-type]
        opts,
        inspect=lambda repo: details(repo),
        orchestrator_factory=FakeOrchestrator,  # type: ignore[arg-type]
        smoke=False,
    )
    assert isinstance(out.file, io.StringIO)
    return out.file.getvalue()


def test_yes_mode_deploys_cheapest_and_destroys_at_the_end() -> None:
    vast = FakeVast()
    output = run(vast, DeployOptions(model="Qwen/Qwen2.5-0.5B-Instruct", yes=True))
    assert FakeOrchestrator.runs == [1]
    query = vast.queries[0]
    assert query.min_cuda == 13.0 and query.min_compute_cap == 800
    assert query.max_dph == 2.0  # budget.max_dph default
    assert 2 < query.min_vram_gib < 6
    (dep,) = db.list_all()
    assert dep.status == db.DESTROYED and vast.destroyed == [dep.instance_id]
    assert secrets.get_deployment_key(dep.name) is None
    assert "OpenAI-compatible endpoint" in output


def test_confirmation_defaults_to_nothing_rented() -> None:
    vast = FakeVast()
    run(
        vast,
        DeployOptions(model="Qwen/Qwen2.5-0.5B-Instruct", context=4096),
        answers=["vllm", 0, False],  # engine, first GPU, then decline billing
    )
    assert vast.created == [] and db.list_all() == []


def test_host_failure_retries_on_another_machine() -> None:
    vast = FakeVast()
    failure = DeployError("host broke", phase=Phase.PULLING_IMAGE, host_problem=True)
    run(
        vast,
        DeployOptions(model="Qwen/Qwen2.5-0.5B-Instruct", yes=True),
        outcomes=[failure, None],
    )
    assert FakeOrchestrator.runs == [1, 2]
    assert vast.queries[-1].exclude_machine_ids == [100]  # the failed machine, not just the offer
    first, second = (c["id"] for c in vast.created)
    assert vast.destroyed == [first, second]  # failed one at once, good one at the end
    (dep,) = db.list_all()
    assert dep.instance_id == second


def test_model_problem_is_not_retried() -> None:
    vast = FakeVast()
    failure = DeployError("The GPU ran out of memory", phase=Phase.LOADING, log_tail="OOM")
    output = run(
        vast,
        DeployOptions(model="Qwen/Qwen2.5-0.5B-Instruct", yes=True),
        outcomes=[failure],
    )
    assert FakeOrchestrator.runs == [1]
    assert vast.destroyed == [vast.created[0]["id"]]
    (dep,) = db.list_all()
    assert dep.status == db.FAILED and dep.error == "The GPU ran out of memory"
    assert "OOM" in output


def test_interrupt_asks_and_destroys() -> None:
    vast = FakeVast()
    run(
        vast,
        DeployOptions(model="Qwen/Qwen2.5-0.5B-Instruct", context=4096),
        answers=["vllm", 0, True, True],  # engine, GPU, start billing, destroy after Ctrl+C
        outcomes=[KeyboardInterrupt()],
    )
    assert vast.destroyed == [vast.created[0]["id"]]
    assert db.list_all()[0].status == db.FAILED


def test_offer_above_budget_is_refused() -> None:
    vast = FakeVast(offers=[offer(9, 900, dph=5.0)])
    with pytest.raises(SummonError, match="above your"):
        run(vast, DeployOptions(model="Qwen/Qwen2.5-0.5B-Instruct", offer_id=9, yes=True))
    assert vast.created == []


def test_gguf_model_is_rejected_when_no_files() -> None:
    vast = FakeVast()
    out = console()
    with pytest.raises(SummonError, match="No usable GGUF"):
        deploy_wizard.run_deploy(
            out,
            ScriptedPrompter([]),
            vast,  # type: ignore[arg-type]
            DeployOptions(model="x/y-GGUF", yes=True),
            inspect=lambda repo: details(repo, fmt="gguf", quant="GGUF"),
            smoke=False,
        )
    assert vast.queries == [] and vast.created == []


def test_reconcile_marks_vanished_and_finds_orphans() -> None:
    vast = FakeVast()
    gone = db.insert(
        db.Deployment(
            name="gone-0001", model_id="m", engine="vllm", served_name="m", context=4096,
            remote_port=8000, status="ready", created_at=db.now(), instance_id=111,
        )
    )  # fmt: skip
    orphan_id = vast.create_instance(1, label="summon:someone-else")
    rows, orphans = reconcile(vast)  # type: ignore[arg-type]
    assert db.get(gone.name).status == db.DESTROYED  # type: ignore[union-attr]
    assert [o.id for o in orphans] == [orphan_id]
    assert rows[0][1] is None


def test_smoke_test_parses_reply() -> None:
    from summon.deploy import health

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": " Hi there! "}}],
                "usage": {"completion_tokens": 20},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        result = health.smoke_test(http, "http://x", api_key="k", served_name="m")
    assert result.reply == "Hi there!" and result.completion_tokens == 20
