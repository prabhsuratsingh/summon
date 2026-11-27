"""Rendering assistant replies: Markdown + math, streamed block by block.

Streaming strategy: a reply is split into blocks at blank lines (outside code fences
and display math). Finished blocks are printed for good - with math converted, since a
finished block holds complete LaTeX - and only the block still being written lives in a
small ``rich.live`` region. That keeps the live region short, so long replies scroll
normally instead of fighting the terminal height.

Math delimiters: ``$$…$$`` and ``\\[…\\]`` (display), ``$…$`` and ``\\(…\\)`` (inline).
Nothing inside code is touched. ``$5 and $10`` stays currency: an opening ``$`` must be
followed by a non-space, a closing ``$`` preceded by a non-space and not followed by a digit.
"""

import re
from dataclasses import dataclass
from typing import Literal

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.padding import Padding
from rich.text import Text

from summon.chat.mathtext import to_unicode

MathMode = Literal["unicode", "raw"]
Kind = Literal["text", "code", "inline", "display"]

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~])")


@dataclass(frozen=True)
class Segment:
    kind: Kind
    content: str  # math without delimiters; text/code verbatim
    raw: str  # exactly as in the source, delimiters included


# --------------------------------------------------------------------------- segmentation


def segments(text: str) -> list[Segment]:
    """Split ``text`` into prose, code (fenced or inline) and math."""
    out: list[Segment] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            out.append(Segment("text", "".join(buf), "".join(buf)))
            buf.clear()

    i, n = 0, len(text)
    at_line_start = True
    while i < n:
        if at_line_start and (m := _FENCE.match(text, i)):
            fence = m.group(1)
            end = _find_fence_end(text, m.end(), fence)
            flush()
            out.append(Segment("code", text[i:end], text[i:end]))
            i = end
            at_line_start = True
            continue
        ch = text[i]
        if ch == "`":
            run = len(text[i:]) - len(text[i:].lstrip("`"))
            close = text.find("`" * run, i + run)
            if close != -1:
                flush()
                seg = text[i : close + run]
                out.append(Segment("code", seg, seg))
                i = close + run
                at_line_start = False
                continue
        math = _match_math(text, i)
        if math is not None:
            kind, content, end = math
            flush()
            out.append(Segment(kind, content, text[i:end]))
            i = end
            at_line_start = False
            continue
        buf.append(ch)
        at_line_start = ch == "\n"
        i += 1
    flush()
    return out


def _find_fence_end(text: str, start: int, fence: str) -> int:
    """Index just after the closing fence line (or end of text if unclosed)."""
    pos = text.find("\n", start)
    if pos == -1:
        return len(text)
    pos += 1
    closing = re.compile(rf"^ {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}[ \t]*$", re.M)
    m = closing.search(text, pos)
    if not m:
        return len(text)
    end = m.end()
    return end + 1 if end < len(text) and text[end] == "\n" else end


def _match_math(text: str, i: int) -> tuple[Kind, str, int] | None:
    if text.startswith("$$", i):
        close = text.find("$$", i + 2)
        if close != -1 and text[i + 2 : close].strip():
            return "display", text[i + 2 : close].strip(), close + 2
        return None
    if text.startswith("\\[", i):
        close = text.find("\\]", i + 2)
        if close != -1:
            return "display", text[i + 2 : close].strip(), close + 2
        return None
    if text.startswith("\\(", i):
        close = text.find("\\)", i + 2)
        if close != -1 and "\n\n" not in text[i:close]:
            return "inline", text[i + 2 : close].strip(), close + 2
        return None
    if text[i] == "$" and (i == 0 or text[i - 1] != "\\"):
        if i + 1 >= len(text) or text[i + 1].isspace() or text[i + 1] == "$":
            return None
        j = i + 1
        while True:
            j = text.find("$", j)
            if j == -1 or "\n" in text[i:j]:
                return None
            if text[j - 1] != "\\" and not text[j - 1].isspace():
                nxt = text[j + 1] if j + 1 < len(text) else ""
                if not nxt.isdigit():
                    return "inline", text[i + 1 : j], j + 1
            j += 1
    return None


# --------------------------------------------------------------------------- rendering


def _escape_md(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text)


def render(text: str, math: MathMode = "unicode") -> RenderableType:
    """A complete reply (or block) as Rich renderables, math converted per ``math``."""
    parts: list[RenderableType] = []
    md: list[str] = []

    def flush() -> None:
        chunk = "".join(md)
        if chunk.strip():
            parts.append(Markdown(chunk))
        md.clear()

    for seg in segments(text):
        if seg.kind in ("text", "code"):
            md.append(seg.raw)
        elif seg.kind == "inline":
            converted = to_unicode(seg.content) if math == "unicode" else None
            if converted is not None:
                md.append(_escape_md(converted))
            else:
                md.append(f"`{seg.raw}`" if "`" not in seg.raw else seg.raw)
        else:  # display
            flush()
            converted = to_unicode(seg.content) if math == "unicode" else None
            if converted is not None:
                parts.append(Padding(Text(converted, justify="center", style="bold"), (1, 2)))
            else:
                parts.append(Markdown(f"```latex\n{seg.content}\n```"))
    flush()
    if not parts:
        return Text("")
    return parts[0] if len(parts) == 1 else Group(*parts)


# --------------------------------------------------------------------------- streaming


def split_blocks(text: str) -> tuple[list[str], str]:
    """``(finished blocks, unfinished tail)``: split at blank lines outside code/display math."""
    blocks: list[str] = []
    start = 0
    in_fence: str | None = None
    in_display = False
    pos = 0
    for line in text.splitlines(keepends=True):
        line_end = pos + len(line)
        stripped = line.strip()
        m = _FENCE.match(line)
        if in_fence is not None:
            if m and m.group(1)[0] == in_fence[0] and len(m.group(1)) >= len(in_fence):
                in_fence = None
        elif m:
            in_fence = m.group(1)
        else:
            if stripped.count("$$") % 2 == 1:
                in_display = not in_display
            if not stripped and not in_display and line.endswith("\n"):
                block = text[start:pos]
                if block.strip():
                    blocks.append(block)
                start = line_end
        pos = line_end
    return blocks, text[start:]


class StreamView:
    """Feed text deltas; finished blocks are printed, the rest shown live."""

    def __init__(self, console: Console, math: MathMode = "unicode") -> None:
        self.console = console
        self.math = math
        self.text = ""
        self._printed = 0  # chars of self.text already committed
        self._blocks = 0
        self._live: Live | None = None
        self._status = ""

    def __enter__(self) -> "StreamView":
        self._live = Live(
            Text(""), console=self.console, refresh_per_second=10, transient=True,
            vertical_overflow="crop",
        )  # fmt: skip
        self._live.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self.finish()

    def feed(self, delta: str) -> None:
        self.text += delta
        blocks, tail = split_blocks(self.text[self._printed :])
        for block in blocks:
            self._commit(block)
        self._printed = len(self.text) - len(tail)
        if self._live is not None:
            self._live.update(self._tail_view(tail))

    def set_status(self, text: str) -> None:
        """Dim one-liner shown while no reply text is pending (e.g. "Thinking...")."""
        self._status = text
        if self._live is not None:
            self._live.update(self._tail_view(self.text[self._printed :]))

    def note(self, text: str) -> None:
        """Print a dim line above the live region."""
        self.console.print(Text(text, style="dim"))

    def finish(self) -> None:
        if self._live is None:
            return
        tail = self.text[self._printed :]
        self._live.update(Text(""))
        self._live.__exit__(None, None, None)
        self._live = None
        if tail.strip():
            self._commit(tail)
        self._printed = len(self.text)

    def _commit(self, block: str) -> None:
        if self._blocks:
            self.console.print()
        self.console.print(render(block, self.math))
        self._blocks += 1

    def _tail_view(self, tail: str) -> RenderableType:
        if not tail.strip():
            return Text(self._status, style="dim")
        height = max(5, self.console.size.height - 4)
        lines = tail.splitlines()
        if len(lines) > height:
            fence = next((ln for ln in lines if _FENCE.match(ln)), None)
            lines = lines[-height:]
            if fence and not any(_FENCE.match(ln) for ln in lines):
                lines.insert(0, fence)
        return Markdown("\n".join(lines))
