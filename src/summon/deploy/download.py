"""Weight download progress, speed, time left and stall detection.

Engines log nothing useful while they download weights, so the orchestrator measures
the engine's download folder on every status check (bytes actually on disk, so files
an engine preallocates do not count as downloaded) and feeds the numbers in here.
"""

from collections import deque
from dataclasses import dataclass, field

GB = 1_000_000_000  # Hugging Face shows decimal GB
_GROWTH_BYTES = 1_000_000  # less than this between checks is "no progress"
_DONE_FRACTION = 0.98  # metadata and rounding: close enough to the expected total
_SETTLED_BYTES = 200_000_000  # judge the speed only after this much (or 5%) has arrived
_SETTLED_FRACTION = 0.05


def _gb(n: float) -> str:
    return f"{n / GB:.1f}"


def _minutes(seconds: float) -> str:
    if seconds < 90:
        return "~1 min"
    if seconds < 90 * 60:
        return f"~{round(seconds / 60)} min"
    return f"~{seconds / 3600:.1f} h"


@dataclass
class DownloadTracker:
    expected: int | None  # total weight bytes, when known
    stall_s: float  # no growth for this long while downloading = stalled
    window_s: float = 60.0  # speed is averaged over this much recent time
    samples: deque[tuple[float, int]] = field(default_factory=deque)
    best: int = 0  # most bytes seen so far
    current: int = 0  # bytes at the latest measurement
    last_growth: float | None = None  # when the bytes last grew noticeably

    def add(self, t: float, downloaded: int) -> None:
        """Growth is judged between consecutive measurements, not against the peak: the
        Hugging Face cache briefly holds a finished file twice (the ``.incomplete`` copy and
        the shared blob store, seen live as 4.3 GB on disk for a 3.1 GB model), and the dip
        after that must not hide the next file's real progress."""
        if self.last_growth is None:
            self.last_growth = t  # the stall clock starts at the first measurement
        elif downloaded > self.current + _GROWTH_BYTES:
            self.last_growth = t
        self.current = downloaded
        self.best = max(self.best, downloaded)
        self.samples.append((t, downloaded))
        while len(self.samples) > 2 and t - self.samples[1][0] >= self.window_s:
            self.samples.popleft()

    @property
    def rate(self) -> float:
        """Bytes per second over the recent window (0 until there are two samples)."""
        if len(self.samples) < 2:
            return 0.0
        (t0, b0), (t1, b1) = self.samples[0], self.samples[-1]
        return max(0.0, (b1 - b0) / (t1 - t0)) if t1 > t0 else 0.0

    @property
    def measured_s(self) -> float:
        return self.samples[-1][0] - self.samples[0][0] if len(self.samples) >= 2 else 0.0

    @property
    def done(self) -> bool:
        return self.expected is not None and 0 < self.expected * _DONE_FRACTION <= self.current

    @property
    def settled(self) -> bool:
        """Enough has arrived for the speed to mean something. The first seconds fetch
        small files and set up connections: seen live (Pythia-1b, 2.1 GB) as "0 MB/s,
        ~17 h left" right before the weights came in at full speed."""
        floor = min(_SETTLED_BYTES, (self.expected or 0) * _SETTLED_FRACTION) or _SETTLED_BYTES
        return self.current >= floor

    @property
    def eta_s(self) -> float | None:
        if not self.expected or self.rate <= 0:
            return None
        return max(0.0, self.expected - self.current) / self.rate

    def stalled(self, now: float) -> bool:
        """No progress for ``stall_s``. Only judged when the total is known and not reached,
        so a finished download whose engine is busy loading is never called stalled."""
        if not self.expected or self.done or self.last_growth is None:
            return False
        return now - self.last_growth >= self.stall_s

    def describe(self) -> str:
        """``38.0 / 65.5 GB · 21 MB/s · ~20 min left``"""
        if self.expected:
            parts = [f"{_gb(min(self.current, self.expected))} / {_gb(self.expected)} GB"]
        else:
            parts = [f"{_gb(self.current)} GB"]
        if self.done:
            return parts[0]
        if len(self.samples) >= 2:
            parts.append(f"{self.rate / 1_000_000:.0f} MB/s")
            eta = self.eta_s
            if eta is not None:
                parts.append(f"{_minutes(eta)} left")
        return " · ".join(parts)
