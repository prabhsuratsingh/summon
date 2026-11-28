"""The main menu: plain ``summon`` with no command.

Every item runs the same code as its subcommand, so the menu is a front door, not a
second implementation. Errors inside an item are shown and lead back to the menu.
"""

from collections.abc import Callable
from dataclasses import dataclass

import typer
from rich.console import Console

from summon import __version__
from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.ui.prompts import Aborted, Prompter

_QUIT = "quit"
_BACK = "back"


@dataclass
class Actions:
    """What each menu item does; tests pass fakes."""

    init: Callable[[], None]
    deploy: Callable[[], None]
    chat: Callable[[str | None], None]
    ls: Callable[[bool], None]
    status: Callable[[str], None]
    logs: Callable[[str, bool], None]  # (name, follow)
    tunnel: Callable[[str], None]
    destroy: Callable[[str], None]
    pause: Callable[[str], None]
    resume: Callable[[str], None]
    history: Callable[[], None]
    credits: Callable[[], None]
    config_show: Callable[[], None]


def default_actions() -> Actions:
    from summon.cli import config_show, init
    from summon.commands import chat as chat_commands
    from summon.commands import credits as credits_commands
    from summon.commands import deploy as deploy_commands

    return Actions(
        init=lambda: init(check=False),
        deploy=lambda: deploy_commands.deploy(),
        chat=lambda name: chat_commands.chat(name),
        ls=lambda all_: deploy_commands.list_deployments(all_=all_),
        status=lambda name: deploy_commands.status(name),
        logs=lambda name, follow: deploy_commands.logs(name, follow=follow),
        tunnel=lambda name: deploy_commands.tunnel(name),
        destroy=lambda name: deploy_commands.destroy(name),
        pause=lambda name: deploy_commands.pause(name),
        resume=lambda name: deploy_commands.resume(name),
        history=lambda: chat_commands.history_list(),
        credits=credits_commands.credits,
        config_show=config_show,
    )


def run_action(console: Console, action: Callable[[], None]) -> None:
    """Run one item; any failure is reported and the menu continues."""
    try:
        action()
    except SummonError as exc:
        console.print(f"[red]Error:[/] {exc.message}")
        if exc.hint:
            console.print(f"[dim]{exc.hint}[/]")
    except (Aborted, KeyboardInterrupt):
        console.print("[yellow]Cancelled.[/]")
    except typer.Exit:
        pass  # the command already said why


def _summary() -> str:
    active = db.list_all(active_only=True)
    if not active:
        return "nothing running"
    paused = [d for d in active if d.status == db.PAUSED]
    burn = sum(d.dph or 0 for d in active if d.status != db.PAUSED)
    burn += sum(d.storage_dph or 0 for d in paused)
    ready = sum(1 for d in active if d.status == "ready")
    parts = [f"{len(active)} deployment{'s' if len(active) != 1 else ''} active"]
    if ready != len(active) - len(paused):
        parts.append(f"{ready} ready")
    if paused:
        parts.append(f"{len(paused)} paused")
    if burn:
        parts.append(f"${burn:.3f}/hr")
    return ", ".join(parts)


def main_items() -> list[tuple[str, str]]:
    """The menu as it should look now: what is offered depends on what exists."""
    has_key = secrets.get(secrets.Secret.VAST_API_KEY) is not None
    active = db.list_all(active_only=True)
    ready = [d for d in active if d.status == "ready"]
    paused = [d for d in active if d.status == db.PAUSED]
    items: list[tuple[str, str]] = []
    if not has_key:
        items.append(("Set up credentials (start here)", "init"))
    items.append(("Deploy a new model", "deploy"))
    if len(ready) == 1:
        items.append((f"Chat with {ready[0].name}", "chat"))
    elif ready:
        items.append(("Chat with a running deployment", "chat"))
    if len(paused) == 1:
        items.append((f"Resume {paused[0].name} (paused)", "resume"))
    if active:
        items.append((f"Manage deployments ({len(active)} active)", "manage"))
    items += [
        ("Past deployments", "past"),
        ("Saved conversations", "history"),
        ("Credits and spending", "credits"),
        ("Settings", "settings"),
    ]
    if has_key:
        items.append(("Credentials", "init"))
    items.append(("Quit", _QUIT))
    return items


def main_menu(console: Console, prompter: Prompter, actions: Actions | None = None) -> None:
    acts = actions or default_actions()
    console.print(f"[bold]summon[/] {__version__} - open LLMs on rented GPUs")
    while True:
        console.print(f"[dim]{_summary()}[/]")
        try:
            choice = prompter.select("What would you like to do?", main_items())
        except (Aborted, KeyboardInterrupt):
            choice = _QUIT
        if choice == _QUIT:
            return
        handlers: dict[str, Callable[[], None]] = {
            "init": acts.init,
            "deploy": acts.deploy,
            "chat": lambda: acts.chat(None),
            "resume": lambda: acts.resume(
                next(d.name for d in db.list_all(active_only=True) if d.status == db.PAUSED)
            ),
            "manage": lambda: manage_deployments(console, prompter, acts),
            "past": lambda: acts.ls(True),
            "history": acts.history,
            "credits": acts.credits,
            "settings": lambda: settings_menu(console, prompter, acts),
        }
        run_action(console, handlers[choice])
        console.print()


def manage_deployments(console: Console, prompter: Prompter, acts: Actions) -> None:
    acts.ls(False)  # also syncs with Vast: vanished instances drop out here
    active = db.list_all(active_only=True)
    if not active:
        return
    choices = [(f"{d.name}  ({d.status.replace('_', ' ')})", d.name) for d in active]
    name = prompter.select("Which deployment?", [*choices, ("Back", _BACK)])
    if name == _BACK:
        return
    dep = db.get(name)
    while dep is not None and dep.is_active:
        items = [("Status and recent log", "status")]
        if dep.status == db.PAUSED:
            items.insert(0, ("Resume and chat (about a minute)", "resume"))
        else:
            if dep.status == "ready":
                items.insert(0, ("Chat", "chat"))
                items.append(("Open the API tunnel (for other tools)", "tunnel"))
            items += [
                ("Engine log", "logs"),
                ("Follow the engine log (Ctrl+C stops)", "follow"),
            ]
            if dep.status == "ready" and not dep.interruptible:
                items.append(("Pause (keep image and weights, disk bills only)", "pause"))
        items += [("Destroy (stop billing)", "destroy"), ("Back", _BACK)]
        action = prompter.select(f"{dep.name}:", items)
        if action == _BACK:
            return
        handlers: dict[str, Callable[[], None]] = {
            "chat": lambda: acts.chat(name),
            "status": lambda: acts.status(name),
            "tunnel": lambda: acts.tunnel(name),
            "logs": lambda: acts.logs(name, False),
            "follow": lambda: acts.logs(name, True),
            "destroy": lambda: acts.destroy(name),
            "pause": lambda: acts.pause(name),
            "resume": lambda: acts.resume(name),
        }
        run_action(console, handlers[action])
        dep = db.get(name)  # destroyed here or by chat's exit question: back to the main menu


def settings_menu(console: Console, prompter: Prompter, acts: Actions) -> None:
    acts.config_show()
    keys = config.all_keys()
    key = prompter.select("Change a setting:", [*((k, k) for k in keys), ("Back", _BACK)])
    if key == _BACK:
        return
    current = config.get_value(config.load(), key)
    raw = prompter.text(f"{key} (empty or 'none' resets to the default):", default=str(current))
    updated = config.set_value(key, raw.strip() or "none")
    console.print(f"{key} = {config.get_value(updated, key)}")
