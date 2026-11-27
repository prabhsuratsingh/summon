"""Command-line entry point.

Commands not built yet name the phase that implements them (see PLAN.md, section 5).
"""

import functools
from collections.abc import Callable
from typing import Annotated, ParamSpec, TypeVar

import keyring
import typer
from rich.console import Console
from rich.table import Table

from summon import __version__
from summon.core import config, paths
from summon.core.errors import SummonError
from summon.hub.inspect import inspect_model
from summon.hub.search import search_models
from summon.ui import init_wizard, model_picker, tables
from summon.ui.prompts import Aborted, QuestionaryPrompter

app = typer.Typer(
    name="summon",
    help="Summon open LLMs onto rented Vast.ai GPUs and chat with them.",
    no_args_is_help=False,
    add_completion=False,
)
config_app = typer.Typer(help="View and change settings.", no_args_is_help=True)
app.add_typer(config_app, name="config")
models_app = typer.Typer(help="Find models on Hugging Face and size them.", no_args_is_help=True)
app.add_typer(models_app, name="models")

console = Console()

P = ParamSpec("P")
R = TypeVar("R")


def friendly_errors(func: Callable[P, R]) -> Callable[P, R]:
    """Show SummonError and cancelled prompts as one-line messages, not tracebacks."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return func(*args, **kwargs)
        except SummonError as exc:
            console.print(f"[red]Error:[/] {exc.message}")
            if exc.hint:
                console.print(f"[dim]{exc.hint}[/]")
            raise typer.Exit(code=1) from exc
        except (Aborted, KeyboardInterrupt) as exc:
            console.print("[yellow]Cancelled.[/]")
            raise typer.Exit(code=130) from exc

    return wrapper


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


# --------------------------------------------------------------------------- init


@app.command()
@friendly_errors
def init(
    check: Annotated[
        bool, typer.Option("--check", help="Validate stored credentials without prompting.")
    ] = False,
) -> None:
    """Set up credentials: Vast.ai API key, Hugging Face token, SSH key."""
    if check:
        results = init_wizard.run_check()
        init_wizard.print_check(console, results)
        if not all(r.ok for r in results):
            raise typer.Exit(code=1)
        return
    init_wizard.run_init(console, QuestionaryPrompter())


# --------------------------------------------------------------------------- config


@config_app.command("show")
@friendly_errors
def config_show() -> None:
    """Show all settings (environment overrides applied)."""
    effective = config.load()
    defaults = config.defaults()
    table = Table(show_header=True, header_style="bold")
    table.add_column("Key")
    table.add_column("Value")
    table.add_column("Default", style="dim")
    for key in config.all_keys():
        value = config.get_value(effective, key)
        default = config.get_value(defaults, key)
        table.add_row(key, _fmt(value), _fmt(default))
    console.print(table)
    console.print(f"[dim]File: {paths.config_file()}[/]")


@config_app.command("get")
@friendly_errors
def config_get(key: Annotated[str, typer.Argument(help="Dotted key, e.g. chat.math")]) -> None:
    """Print one setting."""
    console.print(_fmt(config.get_value(config.load(), key)))


@config_app.command("set")
@friendly_errors
def config_set(
    key: Annotated[str, typer.Argument(help="Dotted key, e.g. chat.math")],
    value: Annotated[str, typer.Argument(help="New value; 'none' resets to the default.")],
) -> None:
    """Change one setting in the config file."""
    updated = config.set_value(key, value)
    console.print(f"{key} = {_fmt(config.get_value(updated, key))}")


@config_app.command("path")
def config_path() -> None:
    """Show where summon keeps its files."""
    console.print(f"Config file : {paths.config_file()}")
    console.print(f"Data dir    : {paths.data_dir()}")
    console.print(f"Secrets     : {type(keyring.get_keyring()).__name__} (service 'summon')")


def _fmt(value: object) -> str:
    return "-" if value is None else str(value)


# --------------------------------------------------------------------------- models


@models_app.command("search")
@friendly_errors
def models_search(
    query: Annotated[str, typer.Argument(help="Search text, e.g. 'qwen 7b'.")] = "",
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, max=100)] = 20,
    gguf: Annotated[
        bool, typer.Option("--gguf", help="Only GGUF repos (Ollama, llama.cpp).")
    ] = False,
    all_models: Annotated[
        bool, typer.Option("--all", help="Include base (non-instruct) models.")
    ] = False,
    no_gated: Annotated[bool, typer.Option("--no-gated", help="Hide gated models.")] = False,
) -> None:
    """Search text-generation models, most downloaded first."""
    with console.status("Searching Hugging Face..."):
        results = search_models(
            query,
            limit=limit,
            gguf_only=gguf,
            instruct_only=not all_models,
            include_gated=not no_gated,
        )
    if not results:
        console.print("[yellow]No matching models.[/] Try a broader query or --all.")
        raise typer.Exit(code=1)
    console.print(tables.search_table(results))


@models_app.command("info")
@friendly_errors
def models_info(
    repo_id: Annotated[str, typer.Argument(help="Repo id, e.g. Qwen/Qwen2.5-7B-Instruct.")],
    variant: Annotated[
        str | None, typer.Option("--variant", "-v", help="GGUF quantization, e.g. Q4_K_M.")
    ] = None,
) -> None:
    """Exact size, VRAM needs per context length, access status."""
    with console.status(f"Inspecting {repo_id}..."):
        details = inspect_model(repo_id)
    chosen = details.variant(variant) if variant else None
    console.print(tables.details_view(details, chosen))


@models_app.command("pick")
@friendly_errors
def models_pick() -> None:
    """Interactively search and choose a model (the deploy wizard's first step)."""
    selection = model_picker.pick_model(console, QuestionaryPrompter())
    suffix = f" ({selection.variant.label})" if selection.variant else ""
    console.print(f"[green]Selected[/] {selection.repo_id}{suffix}")


# --------------------------------------------------------------------------- later phases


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
