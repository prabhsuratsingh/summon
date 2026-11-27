"""Command-line entry point.

Phase 0 only wires up the command surface. Each command names the build phase
that implements it (see PLAN.md, section 5).
"""

from typing import Annotated

import typer
from rich.console import Console

from summon import __version__

app = typer.Typer(
    name="summon",
    help="Summon open LLMs onto rented Vast.ai GPUs and chat with them.",
    no_args_is_help=False,
    add_completion=False,
)
console = Console()


def _not_yet(phase: int) -> None:
    console.print(f"[yellow]Not implemented yet[/] (planned for Phase {phase}, see PLAN.md).")
    raise typer.Exit(code=1)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"summon {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Run without a command to open the interactive menu."""
    if ctx.invoked_subcommand is None:
        console.print(f"[bold]summon[/] {__version__}")
        console.print("The interactive menu arrives in a later phase. Try [cyan]summon --help[/].")


@app.command()
def init() -> None:
    """Set up credentials: Vast.ai API key, SSH key, Hugging Face token."""
    _not_yet(1)


@app.command()
def deploy() -> None:
    """Search a model, pick an engine and a GPU, and deploy it."""
    _not_yet(4)


@app.command()
def chat(name: Annotated[str | None, typer.Argument(help="Deployment name.")] = None) -> None:
    """Chat with a running deployment."""
    _not_yet(5)


@app.command("ls")
def list_deployments() -> None:
    """List deployments with status and cost."""
    _not_yet(4)


@app.command()
def destroy(name: Annotated[str, typer.Argument(help="Deployment name.")]) -> None:
    """Destroy a deployment's instance and stop billing."""
    _not_yet(4)


@app.command()
def credits() -> None:
    """Show Vast.ai balance, burn rate and hours left."""
    _not_yet(6)
