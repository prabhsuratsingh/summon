"""Interactive prompts behind a small interface, so wizards can be tested with scripted answers."""

from collections.abc import Sequence
from typing import Protocol, TypeVar, cast

import questionary

T = TypeVar("T")


class Aborted(Exception):
    """The user cancelled a prompt (Ctrl+C or Esc)."""


class Prompter(Protocol):
    def secret(self, message: str) -> str: ...
    def text(self, message: str, default: str = "") -> str: ...
    def confirm(self, message: str, default: bool = True) -> bool: ...
    def select(
        self, message: str, choices: Sequence[tuple[str, T]], default: T | None = None
    ) -> T: ...


class QuestionaryPrompter:
    """Real prompts in the terminal."""

    def secret(self, message: str) -> str:
        return str(_answer(questionary.password(message).ask()))

    def text(self, message: str, default: str = "") -> str:
        return str(_answer(questionary.text(message, default=default).ask()))

    def confirm(self, message: str, default: bool = True) -> bool:
        return bool(_answer(questionary.confirm(message, default=default).ask()))

    def select(self, message: str, choices: Sequence[tuple[str, T]], default: T | None = None) -> T:
        q_choices = [questionary.Choice(title=title, value=value) for title, value in choices]
        default_choice = next((c for c in q_choices if c.value == default), None)
        answer = questionary.select(message, choices=q_choices, default=default_choice).ask()
        return cast(T, _answer(answer))


def _answer(value: object) -> object:
    if value is None:  # questionary returns None when the prompt is cancelled
        raise Aborted
    return value
