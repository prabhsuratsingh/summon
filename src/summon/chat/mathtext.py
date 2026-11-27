# ruff: noqa: RUF001 - look-alike math symbols are the point of this module
"""LaTeX math -> readable Unicode (``\\frac{a}{b} + \\alpha^2`` -> ``a/b + α²``).

flatlatex does the conversion. It is lenient: unknown commands come back as literal
``\\name`` text. So we (1) teach it the commands models use most, (2) protect text and
function names with non-breaking spaces, (3) treat any leftover ``\\command`` as failure,
so the caller shows raw LaTeX instead. pylatexenc is the fallback when flatlatex crashes.
"""

import re
from functools import cache

import flatlatex
from pylatexenc.latex2text import LatexNodes2Text

NBSP = "\u00a0"  # protected space: flatlatex never strips it

# fmt: off
_FUNCTIONS = [
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "log",
    "ln",
    "exp",
    "lim",
    "max",
    "min",
    "sup",
    "inf",
    "det",
    "gcd",
    "lcm",
    "arg",
    "deg",
    "dim",
    "ker",
    "Pr",
    "argmax",
    "argmin",
]
# fmt: on

# Commands without arguments: name -> replacement.
_ALIASES: dict[str, str] = {
    r"\le": r"\leq",
    r"\ge": r"\geq",
    r"\ne": r"\neq",
    r"\implies": "⟹",
    r"\impliedby": "⟸",
    r"\iff": "⟺",
    r"\to": "→",
    r"\gets": "←",
    r"\mapsto": "↦",
    r"\land": "∧",
    r"\lor": "∨",
    r"\lnot": "¬",
    r"\ldots": "…",
    r"\dots": "…",
    r"\cdots": "⋯",
    r"\vdots": "⋮",
    r"\ddots": "⋱",
    r"\qquad": NBSP * 4,
    r"\quad": NBSP * 2,
    r"\displaystyle": "",
    r"\textstyle": "",
    r"\limits": "",
    r"\nolimits": "",
    r"\varnothing": "∅",
    r"\emptyset": "∅",
    r"\therefore": "∴",
    r"\because": "∵",
    r"\checkmark": "✓",
    r"\triangle": "△",
    r"\angle": "∠",
    r"\degree": "°",
    r"\circ": "∘",
    r"\ell": "ℓ",
    r"\hbar": "ℏ",
    r"\Re": "ℜ",
    r"\Im": "ℑ",
    r"\aleph": "ℵ",
    r"\bmod": f"{NBSP}mod{NBSP}",
}
# Commands with arguments: name -> (argument count, replacement using #1, #2).
_MACROS: dict[str, tuple[int, str]] = {
    r"\boxed": (1, "[#1]"),
    r"\overline": (1, r"\bar{#1}"),
    r"\widehat": (1, r"\hat{#1}"),
    r"\widetilde": (1, r"\tilde{#1}"),
    r"\pmod": (1, f"{NBSP}(mod{NBSP}#1)"),
    r"\xrightarrow": (1, "─#1→"),
    r"\xleftarrow": (1, "←#1─"),
    r"\dfrac": (2, r"\frac{#1}{#2}"),
    r"\tfrac": (2, r"\frac{#1}{#2}"),
    r"\cfrac": (2, r"\frac{#1}{#2}"),
    r"\binom": (2, "C(#1,#2)"),
    r"\dbinom": (2, "C(#1,#2)"),
}

_TEXT_CMDS = re.compile(
    r"\\(?:text|textrm|textit|textbf|mathrm|operatorname\*?|mbox|textnormal|mathit)"
    r"\s*\{([^{}]*)\}"
)
_SIZING = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)[lr]?(?![A-Za-z])\s*")
_SPACING = re.compile(r"\\[,:;> ]|~")
_NEG_SPACE = re.compile(r"\\!")
_ROOT_3 = re.compile(r"\\sqrt\s*\[\s*3\s*\]")
_ROOT_4 = re.compile(r"\\sqrt\s*\[\s*4\s*\]")
_ESCAPED_BRACE = re.compile(r"\\([{}])")
_LEFTOVER = re.compile(r"\\[A-Za-z]+")
_RELATIONS = "=≠≤≥≈≡∼≅∝<>→←↦⟹⟸⟺∈∉⊂⊆⊃⊇"
_RELATION_SPACING = re.compile(rf"\s*([{_RELATIONS}])\s*")
_FN_IN_PARENS = re.compile(rf"\(({'|'.join(_FUNCTIONS)})\)")
_OPEN, _CLOSE = "\u2774", "\u2775"  # stand-ins for \{ and \} while flatlatex runs


@cache
def _converter() -> flatlatex.converter:
    # allow_zw=False: \frac{n(n+1)}{2} -> (n(n+1))/2, not tiny super/subscript glyphs
    conv = flatlatex.converter(allow_zw=False, keep_spaces=True)
    for name, value in _ALIASES.items():
        conv.add_newcommand(rf"\newcommand{{{name}}}{{{value}}}")
    for name, (nargs, value) in _MACROS.items():
        conv.add_newcommand(rf"\newcommand{{{name}}}[{nargs}]{{{value}}}")
    for fn in _FUNCTIONS:
        conv.add_newcommand(rf"\newcommand{{\{fn}}}{{{NBSP}{fn}{NBSP}}}")
    return conv


def _prepare(latex: str) -> str:
    s = latex.strip()
    s = _TEXT_CMDS.sub(lambda m: m.group(1).replace(" ", NBSP), s)
    s = _SIZING.sub("", s)
    s = _SPACING.sub(NBSP, s)
    s = _NEG_SPACE.sub("", s)
    s = s.replace("'", "′")
    s = _ROOT_3.sub("∛", s)
    s = _ROOT_4.sub("∜", s)
    return _ESCAPED_BRACE.sub(lambda m: _OPEN if m.group(1) == "{" else _CLOSE, s)


def _finish(text: str) -> str:
    text = text.replace(_OPEN, "{").replace(_CLOSE, "}")
    text = _RELATION_SPACING.sub(r" \1 ", text)
    text = text.replace(NBSP, " ")
    text = re.sub(r"(\w) ([(\[])", r"\1\2", text)  # "sin (x)" -> "sin(x)"
    text = re.sub(r"([(\[]) +", r"\1", text)
    text = re.sub(r" +([)\]])", r"\1", text)
    text = _FN_IN_PARENS.sub(r"\1", text)  # "(lim)[n → ∞]" -> "lim[n → ∞]"
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _with_pylatexenc(latex: str) -> str | None:
    try:
        text = LatexNodes2Text(math_mode="text").latex_to_text(latex)
    except Exception:
        return None
    return None if _LEFTOVER.search(text) else text


def to_unicode(latex: str) -> str | None:
    """Readable Unicode for ``latex`` (math content without delimiters), or None."""
    if not latex.strip() or r"\begin" in latex:
        return None  # matrices and aligned equations are unreadable on one line
    prepared = _prepare(latex)
    try:
        out: str | None = _converter().convert(prepared)
    except Exception:
        out = None
    if out is None:  # flatlatex crashed: try the other parser
        out = _with_pylatexenc(prepared)
    if out is None or _LEFTOVER.search(out):
        return None  # an unknown command: raw LaTeX beats silently dropping it
    return _finish(out) or None  # empty output for real input: something was swallowed
