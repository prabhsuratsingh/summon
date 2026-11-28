"""Interruptible (bid) rentals: pricing, the bid sent to Vast, and what the user is told."""

import io
from pathlib import Path

import pytest
from conftest import ScriptedPrompter
from deploy_fakes import FakeSsh, FakeVast, details, new_deployment, offer, status
from rich.console import Console
from test_orchestrator import SPEC, make

from summon.core import config, db
from summon.providers.vast.models import Instance
from summon.ui import deploy_wizard, tables
from summon.ui.deploy_wizard import DeployOptions


@pytest.fixture(autouse=True)
def ssh_key_configured() -> None:
    config.set_value("ssh.key_path", str(Path("/tmp/fake_key")))


def test_bid_is_a_little_above_the_minimum() -> None:
    # From a live type=bid search: dph_total is the minimum bid plus storage.
    o = offer(dph=0.0617, min_bid=0.0533)
    assert o.bid_price() == pytest.approx(0.0586, abs=1e-4)
    assert o.bid_dph_total() == pytest.approx(0.0617 + 0.0586 - 0.0533, abs=1e-4)
    assert tables.offer_choice_label(o, interruptible=True).count("$ 0.067/hr") == 1


def test_orchestrator_bids_and_records_the_rental() -> None:
    vast = FakeVast()
    orch, _ = make(vast, FakeSsh([status("INFO: Application startup complete.")]))
    orch.interruptible = True
    dep = new_deployment()
    orch.run(dep, SPEC, offer(3, dph=0.0617, min_bid=0.0533), disk_gib=40)
    assert vast.created[0]["bid_price"] == pytest.approx(0.0586, abs=1e-4)
    stored = db.get(dep.name)
    assert stored is not None and stored.interruptible  # survives the round trip as a bool
    assert stored.dph == pytest.approx(0.067, abs=1e-3)


def test_on_demand_sends_no_bid() -> None:
    vast = FakeVast()
    orch, _ = make(vast, FakeSsh([status("INFO: Application startup complete.")]))
    orch.run(new_deployment(), SPEC, offer(3), disk_gib=40)
    assert vast.created[0].get("bid_price") is None
    assert db.get("qwen-0001").interruptible is False  # type: ignore[union-attr]


def test_wizard_searches_bids_and_warns_before_billing() -> None:
    vast = FakeVast(offers=[offer(1, 100, dph=0.0617, min_bid=0.0533)])
    out = Console(file=io.StringIO(), width=140)
    deploy_wizard.run_deploy(
        out, ScriptedPrompter(["vllm", 0, False]), vast,  # type: ignore[arg-type]
        DeployOptions(model="Qwen/Qwen2.5-0.5B-Instruct", context=4096, interruptible=True),
        inspect=lambda repo: details(repo), smoke=False,
    )  # fmt: skip
    assert vast.queries[0].interruptible
    assert isinstance(out.file, io.StringIO)
    text = out.file.getvalue()
    assert "interruptible" in text and "$0.067/hr" in text
    assert "summon bids $0.059/hr" in text and "disk keeps billing" in text
    assert vast.created == []  # declined


def test_a_stopped_bid_instance_is_flagged_as_outbid() -> None:
    dep = new_deployment()
    db.update(dep, interruptible=True, instance_id=5, gpu_name="RTX 3060", dph=0.067)
    inst = Instance.model_validate({"id": 5, "actual_status": "exited", "dph_total": 0.067})
    c = Console(file=io.StringIO(), width=160)
    c.print(tables.deployments_table([(dep, inst)]))
    c.print(tables.deployment_view(dep, inst))
    assert isinstance(c.file, io.StringIO)
    text = c.file.getvalue()
    assert "outbid?" in text and "(bid)" in text
    assert "probably outbid" in text and "interruptible" in text
