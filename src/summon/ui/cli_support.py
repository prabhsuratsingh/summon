"""Shared console and error handling for CLI commands."""

import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import typer
from rich.console import Console

from summon.core.errors import SummonError
from summon.ui.prompts import Aborted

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
