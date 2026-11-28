"""``--json`` output: plain, parseable, and without anything secret."""

import contextlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from deploy_fakes import FakeVast, new_deployment, offer
from typer.testing import CliRunner

from summon.chat import history
from summon.cli import app
from summon.commands import deploy as deploy_commands
from summon.commands import vast as vast_commands
from summon.core import db, secrets
from summon.ui.cli_support import emit_json

runner = CliRunner()


@pytest.fixture
def fake_vast(monkeypatch: pytest.MonkeyPatch) -> FakeVast:
    vast = FakeVast(offers=[offer(1, 100, dph=0.0617, min_bid=0.0533)])

    @contextlib.contextmanager
    def client() -> Iterator[FakeVast]:
        yield vast

    monkeypatch.setattr(deploy_commands, "client_from_secrets", client)
    monkeypatch.setattr(vast_commands, "client_from_secrets", client)
    return vast


def test_emit_json_handles_dataclasses_models_and_dates(capsys: pytest.CaptureFixture[str]) -> None:
    emit_json({"when": datetime(2026, 11, 28, tzinfo=UTC), "offer": offer(7), "dep": None})
    data = json.loads(capsys.readouterr().out)
    assert data["when"] == "2026-11-28T00:00:00+00:00" and data["offer"]["id"] == 7


def test_ls_json_joins_records_with_live_instances(fake_vast: FakeVast) -> None:
    dep = new_deployment()
    instance_id = fake_vast.create_instance(1, label=dep.label)
    db.update(dep, instance_id=instance_id, status="ready", dph=0.1)
    secrets.put_deployment_key(dep.name, "super-secret-key")
    result = runner.invoke(app, ["ls", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    (row,) = data["deployments"]
    assert row["name"] == "qwen-0001" and row["active"] and row["engine"] == "vllm"
    assert row["instance"]["id"] == instance_id and row["instance"]["status"] == "running"
    assert data["unknown_summon_instances"] == []
    assert "super-secret-key" not in result.output


def test_status_json_keeps_the_engine_name(fake_vast: FakeVast) -> None:
    new_deployment()  # not rented yet: nothing to SSH into
    result = runner.invoke(app, ["status", "qwen-0001", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["engine"] == "vllm" and data["engine_status"] is None


def test_gpus_search_json_prices_bids(fake_vast: FakeVast) -> None:
    result = runner.invoke(app, ["gpus", "search", "--interruptible", "--json"])
    assert result.exit_code == 0, result.output
    (o,) = json.loads(result.output)
    assert o["bid_price"] == pytest.approx(0.0586, abs=1e-4)
    assert o["price_per_hour"] == pytest.approx(0.067, abs=1e-3)
    assert fake_vast.queries[0].interruptible


def test_history_list_json() -> None:
    conv_id = history.create("Qwen/Qwen2.5-0.5B-Instruct", "qwen-0001", None)
    result = runner.invoke(app, ["history", "list", "--json"])
    assert result.exit_code == 0, result.output
    (conv,) = json.loads(result.output)
    assert conv["id"] == conv_id and conv["deployment_name"] == "qwen-0001"


def test_every_listing_command_offers_json() -> None:
    commands: list[list[str]] = [
        ["ls"], ["status"], ["credits"], ["gpus", "search"], ["models", "search"],
        ["history", "list"],
    ]  # fmt: skip
    for command in commands:
        result = runner.invoke(app, [*command, "--help"])
        assert "--json" in result.output, command
