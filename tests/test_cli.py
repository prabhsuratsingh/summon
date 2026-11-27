import pytest
from typer.testing import CliRunner

from summon import __version__
from summon.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("init", "deploy", "chat", "ls", "destroy", "credits"):
        assert command in result.output


def test_no_args_shows_banner() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert "summon" in result.output


def test_unimplemented_command_exits_nonzero() -> None:
    result = runner.invoke(app, ["credits"])
    assert result.exit_code == 1
    assert "Phase 6" in result.output


def test_config_set_show_get() -> None:
    result = runner.invoke(app, ["config", "set", "chat.math", "raw"])
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ["config", "get", "chat.math"]).output.strip() == "raw"
    show = runner.invoke(app, ["config", "show"])
    assert show.exit_code == 0
    assert "chat.math" in show.output


def test_config_set_invalid_is_friendly() -> None:
    result = runner.invoke(app, ["config", "set", "chat.math", "fancy"])
    assert result.exit_code == 1
    assert "Invalid value" in result.output
    assert "Traceback" not in result.output


def test_init_check_without_credentials_fails() -> None:
    result = runner.invoke(app, ["init", "--check"])
    assert result.exit_code == 1
    assert "Run summon init" in result.output


def test_models_search_and_info_use_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_model_picker import details, summary

    from summon import cli

    monkeypatch.setattr(cli, "search_models", lambda q, **kw: [summary("Qwen/Qwen2.5-7B-Instruct")])
    monkeypatch.setattr(cli, "inspect_model", lambda repo: details(repo, fmt="gguf"))
    result = runner.invoke(app, ["models", "search", "qwen"])
    assert result.exit_code == 0, result.output
    assert "Qwen/Qwen2.5" in result.output
    info = runner.invoke(app, ["models", "info", "x/y-GGUF", "--variant", "Q8_0"])
    assert info.exit_code == 0, info.output
    assert "VRAM for Q8_0" in info.output
    bad = runner.invoke(app, ["models", "info", "x/y-GGUF", "--variant", "Q5_K_M"])
    assert bad.exit_code == 1 and "No GGUF variant" in bad.output


def test_models_search_no_results(monkeypatch: pytest.MonkeyPatch) -> None:
    from summon import cli

    monkeypatch.setattr(cli, "search_models", lambda q, **kw: [])
    result = runner.invoke(app, ["models", "search", "zzz"])
    assert result.exit_code == 1


def _store_vast_key() -> None:
    from summon.core import secrets
    from summon.core.secrets import Secret

    secrets.put(Secret.VAST_API_KEY, "vast-key-for-tests")


def test_gpus_search_requires_key() -> None:
    result = runner.invoke(app, ["gpus", "search", "--vram", "24"])
    assert result.exit_code == 1
    assert "summon init" in result.output


def test_gpus_search_lists_offers() -> None:
    import httpx
    import respx

    from summon.providers.vast.client import BASE_URL

    _store_vast_key()
    offer = {"id": 55, "gpu_name": "RTX 4090", "gpu_ram": 24564, "dph_total": 0.35}
    with respx.mock:
        route = respx.post(f"{BASE_URL}/bundles/").mock(
            return_value=httpx.Response(200, json={"offers": [offer]})
        )
        result = runner.invoke(app, ["gpus", "search", "--vram", "24", "--gpu", "RTX 4090"])
    assert result.exit_code == 0, result.output
    assert "RTX 4090" in result.output and "$0.350" in result.output
    import json as _json

    assert _json.loads(route.calls.last.request.content)["gpu_name"] == {"in": ["RTX 4090"]}


def test_vast_instances_and_destroy_yes() -> None:
    import httpx
    import respx

    from summon.providers.vast.client import BASE_URL, ROOT_URL

    _store_vast_key()
    inst = {
        "id": 9,
        "label": "summon:x",
        "actual_status": "running",
        "gpu_name": "RTX 3090",
        "dph_total": 0.2,
    }
    with respx.mock:
        respx.get(f"{ROOT_URL}/api/v1/instances/").mock(
            return_value=httpx.Response(200, json={"instances": [inst], "next_token": None})
        )
        respx.get(f"{BASE_URL}/instances/9/").mock(
            return_value=httpx.Response(200, json={"instances": inst})
        )
        destroy = respx.delete(f"{BASE_URL}/instances/9/").mock(
            return_value=httpx.Response(200, json={"success": True})
        )
        listing = runner.invoke(app, ["vast", "instances"])
        gone = runner.invoke(app, ["vast", "destroy", "9", "--yes"])
    assert listing.exit_code == 0 and "summon:x" in listing.output
    assert gone.exit_code == 0 and "Destroyed 9" in gone.output
    assert destroy.called
