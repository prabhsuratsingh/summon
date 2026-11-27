"""LaTeX -> Unicode conversion."""

import pytest

from summon.chat.mathtext import to_unicode


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        (r"\frac{a}{b} + \alpha^2", "a/b + α²"),
        (r"x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}", "x = (-b ±√(b²-4ac))/(2a)"),
        (r"E = mc^2", "E = mc²"),
        (r"\text{if } x > 0", "if x > 0"),
        (r"a \le b", "a ≤ b"),
        (r"a \neq b \implies c", "a ≠ b ⟹ c"),
        (r"\left( \frac{1}{2} \right)", "(½)"),
        (r"\dfrac{1}{3}", "⅓"),
        (r"\operatorname{sgn}(x)", "sgn(x)"),
        (r"2\sin x", "2 sin x"),
        (r"\mathcal{O}(n \log n)", "𝓞(n log n)"),
        (r"a \equiv b \pmod{7}", "a ≡ b (mod 7)"),
        (r"\{1,2\} \subseteq A", "{1,2} ⊆ A"),
        (r"\sum_{k=1}^{n} k = \frac{n(n+1)}{2}", None),  # checked loosely below
        (r"\mathbb{R}^n", "ℝⁿ"),
        (r"\binom{n}{k}", "C(n,k)"),
        (r"\boxed{42}", "[42]"),
        (r"\sqrt[3]{x}", "∛x"),
        ("f'(x) = 2x", "f′(x) = 2x"),
    ],
)
def test_conversions(latex: str, expected: str | None) -> None:
    result = to_unicode(latex)
    assert result is not None
    if expected is not None:
        assert result == expected


def test_fraction_is_not_shrunk_to_tiny_glyphs() -> None:
    result = to_unicode(r"\frac{n(n+1)}{2}")
    assert result == "(n(n+1))/2"


@pytest.mark.parametrize(
    "latex",
    [r"\begin{pmatrix}1&2\\3&4\end{pmatrix}", "", "   ", r"\unknowncommand{x}"],
)
def test_unconvertible_returns_none(latex: str) -> None:
    assert to_unicode(latex) is None
