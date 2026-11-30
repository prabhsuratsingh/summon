"""Command-line entry point."""

import sys
from typing import Annotated

import keyring
import typer
from rich.table import Table

from summon import __version__
from summon.commands import chat as chat_commands
from summon.commands import credits as credits_commands
from summon.commands import deploy as deploy_commands
from summon.commands import vast as vast_commands
from summon.core import config, paths
from summon.hub.inspect import inspect_model
from summon.hub.search import search_models
from summon.ui import init_wizard, model_picker, tables
from summon.ui.cli_support import JSON_HELP, console, emit_json, friendly_errors
from summon.ui.prompts import QuestionaryPrompter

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
app.add_typer(vast_commands.gpus_app, name="gpus")
app.add_typer(vast_commands.vast_app, name="vast")
deploy_commands.register(app)
chat_commands.register(app)
credits_commands.register(app)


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
    """Run without a command to open the full-screen app."""
    if ctx.invoked_subcommand is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            # scripts, pipes, CI: no app to drive
            console.print(f"[bold]summon[/] {__version__}")
            console.print("Not a terminal, so no app. Commands: [cyan]summon --help[/]")
            return
        from summon.tui.app import run  # Textual loads only when the app opens

        run()


@app.command()
@friendly_errors
def menu() -> None:
    """The simple arrow-key menu (instead of the full-screen app)."""
    from summon.ui import menu as menu_ui

    menu_ui.main_menu(console, QuestionaryPrompter())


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
    instruct: Annotated[
        bool, typer.Option("--instruct", help="Hide models that look like base models.")
    ] = False,
    no_gated: Annotated[bool, typer.Option("--no-gated", help="Hide gated models.")] = False,
    json_: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    """Search text-generation models, most downloaded first."""
    with console.status("Searching Hugging Face..."):
        results = search_models(
            query,
            limit=limit,
            gguf_only=gguf,
            instruct_only=instruct,
            include_gated=not no_gated,
        )
    if json_:
        emit_json(results)
        if not results:
            raise typer.Exit(code=1)
        return
    if not results:
        console.print("[yellow]No matching models.[/] Try a broader query.")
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
