"""Run summon's terminal wizards inside the full-screen app, unchanged.

The deploy, resume, pause and init flows are written against a rich ``Console`` and a
``Prompter``. In the app they run in a worker thread with:

* :class:`TuiPrompter` - each question becomes a modal dialog; the thread waits for it;
* :func:`pane_console` - output lines go to a pane (colours kept, no cursor tricks);
* :func:`live_factory` - live progress views are drawn in a pane instead of ``rich.Live``.
"""

import io
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import IO, TYPE_CHECKING, Any, TypeVar, cast

from rich.console import Console, RenderableType
from rich.text import Text

from summon.tui import screens
from summon.ui.prompts import Aborted

if TYPE_CHECKING:
    from textual.app import App

T = TypeVar("T")


def on_ui(app: "App[Any]", fn: Callable[..., Any], *args: Any) -> Any:
    """Run ``fn`` on the app's thread, from any thread, and return its result."""
    if threading.get_ident() == getattr(app, "_ui_thread", None):
        return fn(*args)
    return app.call_from_thread(fn, *args)


class TuiPrompter:
    """The ``Prompter`` interface as modal dialogs. Call it from a worker thread only."""

    def __init__(self, app: "App[Any]") -> None:
        self.app = app

    def _ask(self, screen: Any) -> Any:
        done = threading.Event()
        box: list[Any] = []

        def answered(value: Any) -> None:
            box.append(value)
            done.set()

        on_ui(self.app, self.app.push_screen, screen, answered)
        done.wait()
        if box[0] is None:
            raise Aborted
        return box[0]

    def secret(self, message: str) -> str:
        return str(self._ask(screens.TextDialog(message, password=True)))

    def text(self, message: str, default: str = "") -> str:
        return str(self._ask(screens.TextDialog(message, default=default)))

    def confirm(self, message: str, default: bool = True) -> bool:
        return bool(self._ask(screens.ConfirmDialog(message, default=default)))

    def select(self, message: str, choices: Sequence[tuple[str, T]], default: T | None = None) -> T:
        labels = [label for label, _ in choices]
        start = next((i for i, (_, v) in enumerate(choices) if v == default), 0)
        index = self._ask(screens.SelectDialog(message, labels, start))
        return choices[int(index)][1]


class LineWriter(io.TextIOBase):
    """A file that hands each finished line (ANSI colours kept) to ``emit``."""

    def __init__(self, emit: Callable[[Text], None]) -> None:
        self.emit = emit
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self.emit(Text.from_ansi(line))
        return len(s)

    def flush(self) -> None:
        if self._buf:
            line, self._buf = self._buf, ""
            self.emit(Text.from_ansi(line))

    def writable(self) -> bool:
        return True


def pane_console(emit: Callable[[Text], None], width: int = 100) -> Console:
    """A Console whose output becomes lines in a pane. Colours yes; spinners and live
    redraws no (``force_interactive=False``) - the pane is not a cursor-addressed screen."""
    return Console(
        file=cast(IO[str], LineWriter(emit)),
        force_terminal=True,
        force_interactive=False,
        color_system="truecolor",
        width=width,
        soft_wrap=False,
    )


def live_factory(
    show: Callable[[RenderableType | None], None],
) -> Callable[[RenderableType, Console], AbstractContextManager[object]]:
    """``summon.ui.live`` factory: ``show(view)`` while the live view is open, ``show(None)``
    after; the finished view is then printed to the console, as rich's Live leaves it."""

    @contextmanager
    def factory(view: RenderableType, console: Console) -> Iterator[object]:
        show(view)
        try:
            yield view
        finally:
            show(None)
            console.print(view)

    return factory
