"""Splitting replies into prose/code/math, block streaming, rendering."""

import io

from rich.console import Console

from summon.chat.render import StreamView, render, segments, split_blocks


def kinds(text: str) -> list[tuple[str, str]]:
    return [(s.kind, s.content) for s in segments(text) if s.kind != "text"]


def test_inline_and_display_math() -> None:
    assert kinds(r"so $x^2$ and \(y\) then $$\int f$$ or \[z\]") == [
        ("inline", "x^2"),
        ("inline", "y"),
        ("display", r"\int f"),
        ("display", "z"),
    ]


def test_currency_is_not_math() -> None:
    assert kinds("It costs $5 and $10, or $ 3.") == []
    assert kinds("between $5$ and") == [("inline", "5")]


def test_code_is_never_math() -> None:
    text = "use `$x$` here\n```python\ns = '$a$'\n\nprint(s)\n```\nthen $y$"
    found = kinds(text)
    assert found[0][0] == "code" and "$x$" in found[0][1]
    assert found[1][0] == "code" and "print(s)" in found[1][1]
    assert found[2] == ("inline", "y")


def test_split_blocks_respects_fences_and_display_math() -> None:
    text = "para one\n\n```\ncode\n\nmore code\n```\n\n$$\na\n\nb\n$$\n\ntail"
    blocks, rest = split_blocks(text)
    assert blocks == ["para one\n", "```\ncode\n\nmore code\n```\n", "$$\na\n\nb\n$$\n"]
    assert rest == "tail"


def test_split_blocks_waits_for_blank_line() -> None:
    blocks, rest = split_blocks("first line\nstill the same para")
    assert blocks == [] and rest == "first line\nstill the same para"


def _text(renderable: object, width: int = 80) -> str:
    console = Console(file=io.StringIO(), width=width, color_system=None)
    console.print(renderable)
    assert isinstance(console.file, io.StringIO)
    return console.file.getvalue()


def test_render_unicode_and_raw() -> None:
    reply = "Area is $\\pi r^2$.\n\n$$\\frac{1}{2}$$"
    out = _text(render(reply, "unicode"))
    assert "πr²" in out and "½" in out and "$" not in out
    raw = _text(render(reply, "raw"))
    assert "\\pi r^2" in raw and "\\frac{1}{2}" in raw


def test_unconvertible_math_falls_back_to_raw() -> None:
    out = _text(render(r"Matrix $\begin{pmatrix}1\end{pmatrix}$ here", "unicode"))
    assert r"\begin{pmatrix}" in out


def test_markdown_characters_in_converted_math_are_escaped() -> None:
    out = _text(render(r"Then $a * b * c$ ok", "unicode"))
    assert "a * b * c" in out.replace("  ", " ") or "a*b*c" in out


def test_stream_view_commits_finished_blocks() -> None:
    console = Console(file=io.StringIO(), width=80, color_system=None, force_terminal=False)
    with StreamView(console) as view:
        for chunk in ["Hello ", "world.\n", "\nSecond ", "para with $x^2$."]:
            view.feed(chunk)
        assert view.text.endswith("$x^2$.")
    assert isinstance(console.file, io.StringIO)
    out = console.file.getvalue()
    assert "Hello world." in out and "Second para with x²." in out
    assert out.index("Hello") < out.index("Second")
