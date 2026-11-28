"""Shared console and error handling for CLI commands."""

import dataclasses
import functools
import json
import sys
from collections.abc import Callable
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import typer
from pydantic import BaseModel
from rich.console import Console

from summon.core.errors import SummonError
from summon.ui.prompts import Aborted

console = Console()

P = ParamSpec("P")
R = TypeVar("R")

JSON_HELP = "Print JSON instead of a table (for scripts)."


def _plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def emit_json(data: Any) -> None:
    """Machine-readable output: plain JSON on stdout, no colours or wrapping."""
    sys.stdout.write(json.dumps(data, indent=2, default=_plain, ensure_ascii=False) + "\n")
    sys.stdout.flush()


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
