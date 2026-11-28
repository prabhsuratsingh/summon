"""``summon chat`` and ``summon history``."""

from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.markup import escape

from summon.chat import history
from summon.chat.launch import run_chat
from summon.chat.render import render
from summon.chat.repl import history_table
from summon.commands.deploy import reach
from summon.core import db, secrets
from summon.core.errors import SummonError
from summon.deploy import health
from summon.deploy.remote import Tunnel
from summon.engines import registry
from summon.providers.vast.session import client_from_secrets
from summon.ui import deploy_wizard
from summon.ui import pause as pause_ui
from summon.ui.cli_support import JSON_HELP, console, emit_json, friendly_errors
from summon.ui.prompts import Prompter, QuestionaryPrompter

history_app = typer.Typer(help="Saved conversations.", no_args_is_help=True)


def pick_deployment(name: str | None, prompter: Prompter) -> db.Deployment:
    if name:
        dep = db.get(name)
        if dep is None:
            raise SummonError(f"No deployment named '{name}'", hint="See `summon ls`.")
        return dep
    ready = [d for d in db.list_all(active_only=True) if d.status in ("ready", db.PAUSED)]
    if not ready:
        raise SummonError("No running deployment", hint="Start one with `summon deploy`.")
    if len(ready) == 1:
        return ready[0]
    return prompter.select(
        "Which deployment?",
        [
            (
                f"{d.name}  ({d.model_id} on {d.gpu_name})"
                + ("  - paused, resumes first" if d.status == db.PAUSED else ""),
                d,
            )
            for d in ready
        ],
    )


def chat(
    name: Annotated[
        str | None, typer.Argument(help="Deployment name (default: the only one).")
    ] = None,
    math: Annotated[str | None, typer.Option("--math", help="unicode|raw")] = None,
    load: Annotated[
        int | None, typer.Option("--load", help="Continue a saved conversation.")
    ] = None,
    keep: Annotated[bool, typer.Option("--keep", help="Don't offer to destroy on exit.")] = False,
) -> None:
    """Chat with a running deployment."""
    if math not in (None, "unicode", "raw"):
        raise SummonError("--math must be unicode or raw")
    prompter = QuestionaryPrompter()
    dep = pick_deployment(name, prompter)
    if dep.status == db.PAUSED:
        with client_from_secrets() as client:
            running = pause_ui.resume_deployment(console, prompter, client, dep)
            if running is not None:
                deploy_wizard.finish(
                    console, prompter, client, running, deploy_wizard.DeployOptions(keep=keep)
                )
        return
    api_key = secrets.get_deployment_key(dep.name)
    if not api_key:
        raise SummonError(f"No API key stored for {dep.name}")
    engine = registry.get(dep.engine)
    with client_from_secrets() as client:
        with console.status(f"Connecting to {dep.name}..."):
            inst, target = reach(client, dep)
            tunnel = Tunnel(target, dep.remote_port, dep.local_port).open()
            with httpx.Client(timeout=10.0) as http:
                ready = health.wait_ready(
                    http, tunnel.base_url, health_path=engine.health_path, api_key=api_key,
                    served_name=dep.served_name,
                )  # fmt: skip
        try:
            if not ready:
                raise SummonError(
                    f"{dep.name} is not answering", hint=f"Check: summon logs {dep.name}"
                )
            db.update(dep, local_port=tunnel.local_port)
            reason = run_chat(
                console, client, dep, tunnel, target, api_key,
                started_at=inst.start_date, math=math, load_id=load,  # type: ignore[arg-type]
            )  # fmt: skip
        except BaseException:
            deploy_wizard.still_billing_reminder(console, dep)
            raise
        finally:
            tunnel.close()
        deploy_wizard.end_of_session(console, client, dep, prompter, keep=keep, reason=reason)


# --------------------------------------------------------------------------- history


@history_app.command("list")
@friendly_errors
def history_list(
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, max=500)] = 20,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Only this model.")] = None,
    json_: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    """Recent conversations."""
    convs = history.list_recent(limit, model)
    if json_:
        emit_json(convs)
        return
    if not convs:
        console.print("No saved conversations.")
        return
    console.print(history_table(convs))


def _conv(conv_id: int) -> history.Conversation:
    conv = history.get(conv_id)
    if conv is None:
        raise SummonError(f"No conversation {conv_id}", hint="See `summon history list`.")
    return conv


@history_app.command("show")
@friendly_errors
def history_show(
    conv_id: Annotated[int, typer.Argument(help="Conversation id.")],
    math: Annotated[str, typer.Option("--math", help="unicode|raw")] = "unicode",
) -> None:
    """Print a conversation."""
    conv = _conv(conv_id)
    console.rule(f"#{conv.id} {escape(conv.title or '')} · {escape(conv.model_id)}")
    if conv.system_prompt:
        console.print(f"[dim]System: {escape(conv.system_prompt)}[/]")
    for m in history.messages(conv_id):
        if m.role == "user":
            console.print(f"\n[bold cyan]>[/] {escape(m.content)}")
        elif m.role == "assistant":
            console.print(render(m.content, "raw" if math == "raw" else "unicode"))


@history_app.command("export")
@friendly_errors
def history_export(
    conv_id: Annotated[int, typer.Argument(help="Conversation id.")],
    fmt: Annotated[str, typer.Option("--format", "-f", help="md|json")] = "md",
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="File (default: stdout).")
    ] = None,
) -> None:
    """Export a conversation as Markdown or JSON."""
    if fmt not in ("md", "json"):
        raise SummonError("--format must be md or json")
    _conv(conv_id)
    text = history.export(conv_id, fmt)
    if output is None:
        typer.echo(text)
    else:
        output.write_text(text, encoding="utf-8")
        console.print(f"Wrote {output}")


@history_app.command("delete")
@friendly_errors
def history_delete(
    conv_id: Annotated[int, typer.Argument(help="Conversation id.")],
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
) -> None:
    """Delete a conversation."""
    conv = _conv(conv_id)
    if not yes and not QuestionaryPrompter().confirm(
        f"Delete #{conv.id} {conv.title or ''}?", default=False
    ):
        raise typer.Exit(code=1)
    history.delete(conv_id)
    console.print(f"Deleted #{conv_id}.")


def register(app: typer.Typer) -> None:
    app.command()(friendly_errors(chat))
    app.add_typer(history_app, name="history")
