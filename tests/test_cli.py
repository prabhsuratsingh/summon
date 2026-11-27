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
    result = runner.invoke(app, ["deploy"])
    assert result.exit_code == 1
    assert "Phase 4" in result.output
