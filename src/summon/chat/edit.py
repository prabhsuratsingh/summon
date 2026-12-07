"""``/edit``: change a document by asking for it, then save the changed copy.

The model never retypes the document. It replies with find/replace blocks, and summon
applies them to the original, so everything it did not touch stays exactly as it was
(and long documents do not take minutes to come back).

Text files (LaTeX, Markdown, code, ...) are edited as text. Word files are edited
paragraph by paragraph inside ``word/document.xml``: unchanged paragraphs keep their XML
byte for byte, changed ones keep their paragraph style and the formatting of their
first run (mixed formatting inside a changed paragraph is lost), and the rest of the
file (styles, images, headers) is copied as is.
"""

import difflib
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from summon.chat.files import _TEXT_SUFFIXES, CHARS_PER_TOKEN, MAX_FILE_BYTES, _unescape_xml
from summon.core.errors import SummonError

EDIT_RULES = """\
Reply with only the changes, each in exactly this form:

<<<<<<< FIND
text copied exactly from the document
=======
the new text
>>>>>>> REPLACE

- Copy the FIND text character for character. Keep it short but unique: a sentence or \
a few lines, not a whole section.
- To delete text, leave the new text empty. To add text, FIND the line next to where \
it goes and repeat that line together with the new text.
- Use as many blocks as needed.
- Only if the request changes most of the document (for example rewording all of it), \
reply instead with the complete new document in one fenced code block (```), and \
nothing else inside it.
- You may start with one short sentence saying what you changed."""

# Lenient about the markers (models write <<< or SEARCH, or drop the closing line).
_START = r"^[ \t]*<{3,}[ \t]*(?:FIND|SEARCH|ORIGINAL)[ \t]*\n"
_BLOCK = re.compile(
    _START + r"(.*?)^[ \t]*={3,}[ \t]*\n(.*?)"
    r"(?:(^[ \t]*>{3,}[ \t]*(?:REPLACE|UPDATED)?[ \t]*$)|(?=" + _START + r")|\Z)",
    re.S | re.M,
)


@dataclass(frozen=True)
class Change:
    find: str
    replace: str


@dataclass
class Outcome:
    applied: int = 0
    failed: list[str] = field(default_factory=list)  # why each failed block did not apply
    whole: bool = False  # the reply was the whole document, not edits


# --------------------------------------------------------------------------- the model's reply


def parse_changes(reply: str, cut_off: bool = False) -> list[Change]:
    """The find/replace blocks in a reply (fences around them are fine). ``cut_off``:
    the reply hit its length limit, so a last block without its closing line may
    have lost the end of its new text, and is dropped."""
    found = list(_BLOCK.finditer(reply.replace("\r\n", "\n")))
    if cut_off and found and not found[-1].group(3):
        found.pop()
    return [Change(_trim(m.group(1)), _trim(m.group(2))) for m in found]


def _trim(s: str) -> str:
    return s.rstrip("\n")


def apply_changes(text: str, changes: list[Change]) -> tuple[str, Outcome]:
    """Apply each change in order. A FIND must match exactly once: exactly, or else
    with any run of whitespace matching any other (models re-wrap lines)."""
    out = Outcome()
    for i, change in enumerate(changes, 1):
        label = f"Change {i} ({_preview(change.find)})"
        if not change.find.strip():
            out.failed.append(f"{label}: nothing to find")
            continue
        count = text.count(change.find)
        if count == 1:
            text = text.replace(change.find, change.replace, 1)
            out.applied += 1
            continue
        if count > 1:
            out.failed.append(f"{label}: found {count} times; it needs to be unique")
            continue
        pattern = re.compile(r"\s+".join(re.escape(w) for w in change.find.split()))
        matches = list(pattern.finditer(text))
        if len(matches) == 1:
            m = matches[0]
            text = text[: m.start()] + change.replace + text[m.end() :]
            out.applied += 1
        elif matches:
            out.failed.append(f"{label}: found {len(matches)} times; it needs to be unique")
        else:
            out.failed.append(f"{label}: not in the document")
    return text, out


def _preview(s: str, width: int = 40) -> str:
    flat = " ".join(s.split())
    return repr(flat if len(flat) <= width else flat[: width - 3] + "...")


# A fenced block; the last one may be left open when the reply ends.
# A fenced block; group 3 is set when it is closed (a cut-off reply leaves it open).
_FENCED = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n(.*?)(\n[ \t]*\1[ \t]*$|\Z)", re.S | re.M)


def _rewrite(reply: str, current: str) -> tuple[str, bool] | None:
    r"""The complete new document in the reply's one code block, and whether it is
    complete: its block was closed, or it ends the way the document does
    (``\end{document}``). None if there is no such block."""
    found = list(_FENCED.finditer(reply.replace("\r\n", "\n")))
    if len(found) != 1 or not current.strip():
        return None
    text = found[0].group(2)
    if len(text) < 0.5 * len(current):
        return None
    closed = bool(found[0].group(3))
    ending = r"\end{document}"
    if not closed and ending in current and text.rstrip().endswith(ending):
        closed = True
    return text, closed


def whole_document(reply: str, current: str) -> str | None:
    """A reply with the complete new document in one code block (allowed when most
    of it changes). A rewrite that looks cut off is not used: it would delete the
    rest of the document."""
    found = _rewrite(reply, current)
    return found[0] if found and found[1] else None


def why_nothing(reply: str, current: str) -> str:
    """Why a reply with no usable edits changed nothing, in words for the user."""
    found = _rewrite(reply, current)
    if found and not found[1]:
        return (
            "The model's rewrite of the document stops before the end (its code block "
            "never closed), so summon did not use it: that would delete the rest. /more "
            "asks it to continue."
        )
    if _resembles(reply, current):
        return (
            "The model wrote out the document instead of edits, without marking where it "
            "starts and ends (a ``` code block), so summon did not use it."
        )
    return "The model did not reply with any edits."


def _resembles(reply: str, current: str) -> bool:
    """Whether a reply looks like (a version of) the whole document: as long as half of
    it, or repeating a good share of its longer lines."""
    if len(current) >= 500 and len(reply) >= 0.5 * len(current):
        return True
    lines = {ln.strip() for ln in current.splitlines() if len(ln.strip()) > 20}
    return (
        bool(lines)
        and sum(ln in reply for ln in lines) >= 0.3 * len(lines)
        and len(reply) >= 0.3 * len(current)
    )


def diff(old: str, new: str, name: str, context: int = 1) -> list[str]:
    return list(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            f"{name} (before)",
            f"{name} (after)",
            n=context,
            lineterm="",
        )
    )


# --------------------------------------------------------------------------- the document


@dataclass
class EditDoc:
    """A document being edited: its current text and how to write it back."""

    path: Path
    kind: str  # "text" or "docx"
    text: str  # what the model sees (Word: one line per paragraph)
    original: str = ""
    history: list[str] = field(default_factory=list)  # earlier versions, for /edit undo
    encoding: str = "utf-8"
    newline: str = "\n"
    docx_bytes: bytes = b""
    version: int = 1

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def changed(self) -> bool:
        return self.text != self.original

    @property
    def tokens(self) -> int:
        return int(len(self.text) / CHARS_PER_TOKEN)

    def update(self, new_text: str) -> None:
        self.history.append(self.text)
        self.text = new_text
        self.version += 1

    def undo(self) -> bool:
        if not self.history:
            return False
        self.text = self.history.pop()
        self.version += 1
        return True

    def saved_name(self) -> str:
        return f"{self.path.stem}-edited{self.path.suffix}"

    def render(self) -> bytes:
        """The edited file's bytes."""
        if self.kind == "docx":
            return rebuild_docx(self.docx_bytes, self.text)
        text = self.text.replace("\n", self.newline)
        return text.encode(self.encoding)


def open_document(path: str | Path) -> EditDoc:
    p = Path(str(path).strip().strip('"').strip("'")).expanduser()
    if not p.is_file():
        raise SummonError(f"No such file: {p}")
    if p.stat().st_size > MAX_FILE_BYTES:
        raise SummonError(f"{p.name} is too big ({p.stat().st_size / 1e6:.0f} MB)")
    suffix = p.suffix.lower()
    if suffix == ".docx":
        data = p.read_bytes()
        text = "\n".join(para.text for para in docx_paragraphs(_document_xml(data, p.name)))
        return EditDoc(p, "docx", text, text, docx_bytes=data)
    if suffix == ".pdf" or suffix == ".doc":
        raise SummonError(
            f"{p.name} cannot be edited in place",
            hint="/edit works on Word (.docx) and text files (LaTeX, Markdown, code, ...). "
            "/attach reads it, and the model can write a new version as a text file.",
        )
    data = p.read_bytes()
    if suffix not in _TEXT_SUFFIXES and b"\x00" in data[:8192]:
        raise SummonError(
            f"{p.name} looks like a binary file", hint="/edit works on text and .docx."
        )
    for encoding in ("utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "utf-8", "cp1252"):
        try:
            raw = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        newline = "\r\n" if "\r\n" in raw else "\n"
        text = raw.replace("\r\n", "\n")
        return EditDoc(p, "text", text, text, encoding=encoding, newline=newline)
    raise SummonError(f"Could not read {p.name} as text")


def edit_message(doc: EditDoc, request: str) -> str:
    """What the model gets for one change request: the current version, the request
    and the edit format."""
    return (
        f'<document name="{doc.name}" version="{doc.version}">\n{doc.text}\n</document>\n\n'
        f"Change request for {doc.name}: {request.strip()}\n\n{EDIT_RULES}"
    )


def superseded(doc_name: str, version: int, request: str) -> str:
    """What an earlier edit request becomes in the history, once a newer version of
    the document has been sent (no need to keep every copy in the context)."""
    return f"[{doc_name}, version {version}: sent in full then, superseded]\n\n{request}"


# --------------------------------------------------------------------------- long documents

# Long documents are edited in parts, all at once: the server batches the requests,
# so it takes about as long as one part, and no reply comes near the context limit.
PART_TOKENS = 1500
PARTS_FROM_TOKENS = 2500  # documents longer than this are split
NO_CHANGES = "NO CHANGES"


def split_parts(text: str, kind: str, target_tokens: int = PART_TOKENS) -> list[str]:
    """``text`` in consecutive parts of about ``target_tokens``, cut between paragraphs
    (Word: between paragraphs, which are lines). ``"".join(parts) == text``."""
    target = int(target_tokens * CHARS_PER_TOKEN)
    pieces = re.split(r"(?<=\n)" if kind == "docx" else r"(?<=\n\n)", text)
    if kind != "docx":  # code and other text with few blank lines: cut between lines
        pieces = [
            line
            for piece in pieces
            for line in (re.split(r"(?<=\n)", piece) if len(piece) > target else [piece])
        ]
    parts: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > target:
            parts.append(current)
            current = ""
        current += piece
    if current:
        parts.append(current)
    return parts


def part_message(name: str, k: int, n: int, part: str, request: str) -> str:
    rules = EDIT_RULES.replace("the document", "the part").replace(
        "the new document", "the new part"
    )
    return (
        f"This is part {k} of {n} of the document {name}. Apply the change request below "
        f"to this part only; the other parts are handled separately.\n\n"
        f"Change request: {request.strip()}\n\n<part>\n{part}\n</part>\n\n{rules}\n"
        f"- If nothing in this part needs to change, reply with just: {NO_CHANGES}"
    )


def apply_part(part: str, reply: str, finish: str | None) -> tuple[str, Outcome]:
    """One part's reply applied to that part."""
    cut_off = finish == "length"
    changes = parse_changes(reply, cut_off=cut_off)
    if changes:
        return apply_changes(part, changes)
    if NO_CHANGES in reply.upper() and len(reply) < 200:
        return part, Outcome()
    whole = None if cut_off else whole_document(reply, part)
    if whole is not None:
        # Keep the blank lines around the part, which join it to its neighbours.
        lead = part[: len(part) - len(part.lstrip("\n"))]
        trail = part[len(part.rstrip("\n")) :]
        return lead + whole.strip("\n") + trail, Outcome(applied=1, whole=True)
    why = "its reply was cut off" if cut_off else why_nothing(reply, part).rstrip(".").lower()
    return part, Outcome(failed=[why])


# --------------------------------------------------------------------------- Word

_PARA_TAG = re.compile(r"<w:p(?=[ >/])[^>]*?(/?)>|</w:p>")
_TEXT_RUN = re.compile(r"<w:t(?: [^>]*)?>(.*?)</w:t>|<w:t(?: [^>]*)?/>", re.S)


@dataclass(frozen=True)
class Para:
    start: int
    end: int
    xml: str
    text: str


def _document_xml(data: bytes, name: str) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return z.read("word/document.xml").decode("utf-8")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise SummonError(f"{name} is not a valid .docx file") from exc


def _para_text(xml: str) -> str:
    xml = xml.replace("<w:tab/>", "<w:t>\t</w:t>")
    xml = re.sub(r"<w:(?:br|cr)/>", "<w:t> </w:t>", xml)  # a line break inside a paragraph
    return _unescape_xml("".join(m.group(1) or "" for m in _TEXT_RUN.finditer(xml)))


def docx_paragraphs(xml: str) -> list[Para]:
    """The top-level paragraphs of the body, in order. A paragraph nested in another
    (a text box) belongs to its outer paragraph."""
    body = xml.find("<w:body")
    out: list[Para] = []
    depth, start = 0, 0
    for m in _PARA_TAG.finditer(xml, max(body, 0)):
        if m.group(0) == "</w:p>":
            depth -= 1
            if depth == 0:
                chunk = xml[start : m.end()]
                out.append(Para(start, m.end(), chunk, _para_text(chunk)))
        elif m.group(1):  # <w:p/>: an empty paragraph
            if depth == 0:
                out.append(Para(m.start(), m.end(), m.group(0), ""))
        else:
            if depth == 0:
                start = m.start()
            depth += 1
    return out


def rebuild_docx(data: bytes, new_text: str) -> bytes:
    """The .docx with its paragraphs changed to match ``new_text`` (one line each)."""
    xml = _document_xml(data, "document")
    paras = docx_paragraphs(xml)
    old = [p.text for p in paras]
    new = new_text.split("\n")
    pieces: list[str] = []
    pos = 0
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i2 > i1:  # paragraphs replaced or deleted
            start, end = paras[i1].start, paras[i2 - 1].end
        else:  # inserted: right after the paragraph before them (not into a table after it)
            start = end = paras[i1 - 1].end if i1 else paras[0].start if paras else _body_end(xml)
        pieces.append(xml[pos:start])
        replaced = paras[i1:i2]
        lines = new[j1:j2]
        # New paragraphs look like the last replaced one, else the one before them.
        nearby = replaced or paras[max(i1 - 1, 0) : max(i1, 1)]
        style: Para | None = nearby[-1] if nearby else None
        for k, line in enumerate(lines):
            if k < len(replaced):
                pieces.append(_retext(replaced[k].xml, line))
            else:
                pieces.append(_new_paragraph(style.xml if style else "<w:p></w:p>", line))
        if not lines:
            # A table cell needs at least one paragraph: empty it instead of removing it.
            for k in range(i1, i2):
                if _only_paragraphs_in_cell(xml, paras, k, i1, i2):
                    pieces.append(_retext(paras[k].xml, ""))
        pos = end
    pieces.append(xml[pos:])
    new_xml = "".join(pieces).encode("utf-8")
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(out, "w") as dst:
        for item in src.infolist():
            content = new_xml if item.filename == "word/document.xml" else src.read(item)
            dst.writestr(item, content)
    return out.getvalue()


def _body_end(xml: str) -> int:
    sect = xml.rfind("<w:sectPr")
    return sect if sect != -1 else xml.rfind("</w:body>")


def _retext(xml: str, text: str) -> str:
    """The paragraph with its text replaced and everything else kept (style, images,
    links, bookmarks). A small change is made inside the runs, so untouched words keep
    their formatting; a rewrite goes in the first text run and takes its formatting."""
    old = _para_text(xml)
    if old == text:
        return xml
    in_place = _retext_in_runs(xml, old, text)
    if in_place is not None:
        return in_place
    body = re.sub(r"<w:tab/>|<w:br/>|<w:cr/>", "", xml)  # tabs and breaks were in the text
    runs = list(_TEXT_RUN.finditer(body))
    if not runs:
        return _new_paragraph(xml, text) if text else xml
    inner = '</w:t><w:tab/><w:t xml:space="preserve">'.join(
        xml_escape(part) for part in text.split("\t")
    )
    out, pos = [], 0
    for k, m in enumerate(runs):
        out.append(body[pos : m.start()])
        out.append(f'<w:t xml:space="preserve">{inner}</w:t>' if k == 0 else "")
        pos = m.end()
    out.append(body[pos:])
    return "".join(out)


def _retext_in_runs(xml: str, old: str, new: str) -> str | None:
    """Apply a character-level diff to the text runs: kept characters stay in their
    run, new ones join the run of the text they follow. None when that does not fit:
    the paragraph has tabs or breaks, or it was mostly rewritten."""
    if re.search(r"<w:(?:tab|br|cr)/>", xml) or "\t" in new:
        return None
    runs = list(_TEXT_RUN.finditer(xml))
    texts = [_unescape_xml(m.group(1) or "") for m in runs]
    if not runs or "".join(texts) != old:
        return None
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    if matcher.ratio() < 0.6:
        return None
    owner = [k for k, t in enumerate(texts) for _ in t]  # run of each old character
    pieces = [""] * len(runs)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i in range(i1, i2):
                pieces[owner[i]] += old[i]
        elif j2 > j1:
            # Replaced text keeps the format of what it replaces; inserted text
            # continues the text before it.
            at = owner[i1] if tag == "replace" else owner[i1 - 1] if i1 else owner[0]
            pieces[at] += new[j1:j2]
    out, pos = [], 0
    for m, piece in zip(runs, pieces, strict=True):
        out.append(xml[pos : m.start()])
        out.append(f'<w:t xml:space="preserve">{xml_escape(piece)}</w:t>' if piece else "")
        pos = m.end()
    out.append(xml[pos:])
    return "".join(out)


def _new_paragraph(template: str, text: str) -> str:
    """A new paragraph styled like ``template``: its paragraph properties and its
    first run's formatting, and nothing else (no images or ids to duplicate)."""
    m = re.match(r"<w:p(?=[ >/])([^>]*?)/?>", template)
    attrs = re.sub(r'\s+w14:(?:paraId|textId)="[^"]*"', "", m.group(1) if m else "")
    ppr = re.search(r"<w:pPr>.*?</w:pPr>|<w:pPr/>", template, re.S)
    rpr = re.search(r"<w:r(?: [^>]*)?>\s*(<w:rPr>.*?</w:rPr>)", template, re.S)
    run = ""
    if text:
        inner = "<w:tab/>".join(
            f'<w:t xml:space="preserve">{xml_escape(part)}</w:t>' for part in text.split("\t")
        )
        run = f"<w:r>{rpr.group(1) if rpr else ''}{inner}</w:r>"
    return f"<w:p{attrs}>{ppr.group(0) if ppr else ''}{run}</w:p>"


def _only_paragraphs_in_cell(xml: str, paras: list[Para], k: int, i1: int, i2: int) -> bool:
    """Whether paragraph k is the first of a table cell whose paragraphs i1..i2 all go."""
    at = paras[k].start
    cell_start = max(xml.rfind("<w:tc>", 0, at), xml.rfind("<w:tc ", 0, at))
    if cell_start == -1 or cell_start < xml.rfind("</w:tc>", 0, at):
        return False
    cell_end = xml.find("</w:tc>", at)
    in_cell = [j for j, p in enumerate(paras) if cell_start < p.start < cell_end]
    return bool(in_cell) and in_cell[0] == k and all(i1 <= j < i2 for j in in_cell)
