"""Live deploy progress: one line per phase with a tick, a spinner or a circle."""

import time
from collections.abc import Callable

from rich.console import RenderableType
from rich.table import Table
from rich.text import Text

from summon.engines.base import PHASES, Phase

LABELS: dict[Phase, str] = {
    Phase.CREATING: "Rent the GPU",
    Phase.PULLING_IMAGE: "Start the engine image",
    Phase.CONNECTING: "Connect over SSH",
    Phase.DOWNLOADING: "Download the weights",
    Phase.LOADING: "Load into GPU memory",
    Phase.READY: "Ready",
}
_SPINNER = "◐◓◑◒"


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


class ProgressView:
    """Pass to ``rich.live.Live``; call :meth:`update` from the orchestrator's callback."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock: Callable[[], float] = clock or time.monotonic
        self.current: Phase | None = None
        self.detail = ""
        self.started: dict[Phase, float] = {}
        self.finished: dict[Phase, float] = {}

    def update(self, phase: Phase, detail: str = "") -> None:
        now = self._clock()
        if phase != self.current:
            if self.current is not None:
                self.finished[self.current] = now
            for skipped in PHASES[: PHASES.index(phase)]:  # phases the log jumped over
                self.started.setdefault(skipped, now)
                self.finished.setdefault(skipped, now)
            self.started.setdefault(phase, now)
            self.current = phase
        if phase is Phase.READY:
            self.finished[phase] = now
        self.detail = detail

    def __rich__(self) -> RenderableType:
        now = self._clock()
        grid = Table.grid(padding=(0, 1))
        grid.add_column(width=1)
        grid.add_column(min_width=24)
        grid.add_column(justify="right", style="dim", min_width=6)
        grid.add_column(style="dim", overflow="ellipsis", no_wrap=True, max_width=70)
        for phase in PHASES:
            label = LABELS[phase]
            if phase in self.finished:
                took = self.finished[phase] - self.started.get(phase, self.finished[phase])
                grid.add_row(Text("✓", style="green"), label, _duration(took), "")
            elif phase == self.current:
                frame = _SPINNER[int(now * 4) % len(_SPINNER)]
                elapsed = now - self.started.get(phase, now)
                grid.add_row(
                    Text(frame, style="cyan"), Text(label, style="bold"), _duration(elapsed),
                    self.detail,
                )  # fmt: skip
            else:
                grid.add_row(Text("○", style="dim"), Text(label, style="dim"), "", "")
        return grid
