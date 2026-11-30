"""Where live progress views (deploy, resume) are shown.

In the terminal that is ``rich.live.Live``. The full-screen app (``summon.tui``) swaps in
its own factory so the same wizard code draws its progress into a pane instead.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager

from rich.console import Console, RenderableType
from rich.live import Live

LiveFactory = Callable[[RenderableType, Console], AbstractContextManager[object]]


def rich_live(view: RenderableType, console: Console) -> AbstractContextManager[object]:
    return Live(view, console=console, refresh_per_second=4, transient=False)


_factory: LiveFactory = rich_live


def live(view: RenderableType, console: Console) -> AbstractContextManager[object]:
    """A context manager that keeps ``view`` on screen while it is open."""
    return _factory(view, console)


def set_factory(factory: LiveFactory | None) -> None:
    """Use ``factory`` for live views from now on (None: back to the terminal default)."""
    global _factory
    _factory = factory or rich_live
