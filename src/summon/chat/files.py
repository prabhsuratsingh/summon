"""Files in and out of a chat.

In: ``/attach`` reads a document on this computer and sends its text with the next
message. The model only ever sees text: plain text and code as they are, PDFs and Word
files as their extracted text. Nothing is uploaded anywhere but to your own deployment.

Out: models write files as fenced code blocks in their replies ("create a LaTeX file
for this" -> a ```latex block). ``/save`` writes those blocks to disk, named from what
the model said (```latex answer.tex) or from the language.
"""

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_downloads_dir

from summon.core.errors import SummonError

MAX_FILE_BYTES = 20_000_000  # a document this big would not fit any context anyway
CHARS_PER_TOKEN = 3.5

# Told to the model in chat mode, so generated files come with a usable name.
FILE_HINT = (
    "When asked to create or write a file, put its complete contents in one fenced code "
    "block and write the file name after the language, like ```latex answer.tex"
)

_TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".tex", ".bib", ".sty", ".cls", ".csv", ".tsv",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".xml", ".html",
    ".htm", ".css", ".js", ".ts", ".tsx", ".jsx", ".py", ".ipynb", ".r", ".jl", ".m", ".c",
    ".h", ".cpp", ".hpp", ".cc", ".cs", ".java", ".kt", ".go", ".rs", ".rb", ".php", ".swift",
    ".scala", ".sh", ".bash", ".zsh", ".ps1", ".bat", ".sql", ".lua", ".pl", ".log", ".env",
    ".dockerfile", ".makefile", ".gitignore", ".srt", ".vtt",
}  # fmt: skip
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".svg"}

# language (as models write it after ```) -> file extension
EXTENSIONS = {
    "latex": "tex", "tex": "tex", "bibtex": "bib", "python": "py", "py": "py",
    "javascript": "js", "js": "js", "typescript": "ts", "ts": "ts", "tsx": "tsx", "jsx": "jsx",
    "json": "json", "yaml": "yaml", "yml": "yaml", "toml": "toml", "markdown": "md", "md": "md",
    "html": "html", "css": "css", "bash": "sh", "sh": "sh", "shell": "sh", "zsh": "sh",
    "powershell": "ps1", "ps1": "ps1", "sql": "sql", "c": "c", "cpp": "cpp", "c++": "cpp",
    "java": "java", "go": "go", "rust": "rs", "rs": "rs", "ruby": "rb", "php": "php",
    "csv": "csv", "xml": "xml", "r": "r", "julia": "jl", "kotlin": "kt", "swift": "swift",
    "dockerfile": "Dockerfile", "makefile": "Makefile", "text": "txt", "txt": "txt",
    "plaintext": "txt", "ini": "ini", "lua": "lua", "matlab": "m", "scala": "scala",
}  # fmt: skip


# --------------------------------------------------------------------------- in


@dataclass(frozen=True)
class Attachment:
    name: str
    text: str
    kind: str  # "text", "pdf", "docx"

    @property
    def tokens(self) -> int:
        return int(len(self.text) / CHARS_PER_TOKEN)


def read_attachment(path: str | Path) -> Attachment:
    """The text of a document, ready to send to the model."""
    p = Path(str(path).strip().strip('"').strip("'")).expanduser()
    if not p.is_file():
        raise SummonError(f"No such file: {p}")
    if p.stat().st_size > MAX_FILE_BYTES:
        raise SummonError(f"{p.name} is too big ({p.stat().st_size / 1e6:.0f} MB)")
    suffix = p.suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        raise SummonError(
            f"{p.name} is an image",
            hint="summon sends documents as text; images need a vision model, not supported yet.",
        )
    if suffix == ".pdf":
        return Attachment(p.name, _pdf_text(p), "pdf")
    if suffix == ".docx":
        return Attachment(p.name, _docx_text(p), "docx")
    data = p.read_bytes()
    if suffix not in _TEXT_SUFFIXES and b"\x00" in data[:8192]:
        raise SummonError(
            f"{p.name} looks like a binary file",
            hint="Attach text, code, PDF or Word (.docx) documents.",
        )
    for encoding in ("utf-8", "utf-16", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        return Attachment(p.name, text.replace("\r\n", "\n"), "text")
    raise SummonError(f"Could not read {p.name} as text")


def _pdf_text(p: Path) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(p)
        pages = [page.extract_text() or "" for page in reader.pages]
    except (PdfReadError, ValueError, OSError) as exc:
        raise SummonError(f"Could not read {p.name}", hint=str(exc)) from exc
    text = "\n\n".join(f"[page {i}]\n{t.strip()}" for i, t in enumerate(pages, 1) if t.strip())
    if not text:
        raise SummonError(
            f"{p.name} has no text to extract",
            hint="It is probably scanned images; run it through OCR first.",
        )
    return text


def _docx_text(p: Path) -> str:
    """Paragraph text from a .docx (it is a zip of XML) without a Word library."""
    try:
        with zipfile.ZipFile(p) as z:
            xml = z.read("word/document.xml").decode("utf-8")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise SummonError(f"{p.name} is not a valid .docx file") from exc
    paragraphs = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        para = re.sub(r"<w:tab/>", "\t", para)
        para = re.sub(r"<w:br/>", "\n", para)
        text = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", para, flags=re.S))
        paragraphs.append(_unescape_xml(text))
    text = "\n".join(paragraphs).strip()
    if not text:
        raise SummonError(f"{p.name} has no text")
    return text


def _unescape_xml(s: str) -> str:
    return (
        s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
        .replace("&apos;", "'").replace("&amp;", "&")
    )  # fmt: skip


def with_attachments(text: str, attachments: list[Attachment]) -> str:
    """The message the model receives: each document, then what the user typed."""
    if not attachments:
        return text
    blocks = [f'<document name="{a.name}">\n{a.text.strip()}\n</document>' for a in attachments]
    ask = text.strip() or "Please read the attached document(s)."
    return "\n\n".join([*blocks, ask])


_DOC = re.compile(r'<document name="([^"]*)"[^>]*>\n.*?\n</document>\n*', re.S)


def collapse_attachments(content: str) -> str:
    """For showing a saved message: ``[attached: report.pdf]`` instead of the full text."""
    return _DOC.sub(lambda m: f"[attached: {m.group(1)}]\n", content)


# --------------------------------------------------------------------------- out


@dataclass(frozen=True)
class CodeBlock:
    lang: str
    code: str
    filename: str | None  # what the model called it, if it did

    @property
    def lines(self) -> int:
        return self.code.count("\n") + 1


_FENCE = re.compile(r"^([ \t]*)(`{3,}|~{3,})[ \t]*([^\n]*)\n(.*?)\n\1\2[ \t]*$", re.S | re.M)
_FILENAME = re.compile(r"[\w.\-/ ]*\w\.[A-Za-z0-9]{1,8}|Dockerfile|Makefile")


# A file name ending the line before a block: "**answer.tex**", "File: `src/app.py`:".
# The extension must start with a letter, so "version 1.0." is not a file.
_NAME_AT_END = re.compile(r"([\w\-/]*[A-Za-z][\w\-]*\.[A-Za-z][A-Za-z0-9]{0,7})[`*\"')\s:]*$")


def _clean_name(raw: str) -> str | None:
    """A file name if ``raw`` is one (``answer.tex``, ``src/app.py`` -> ``app.py``)."""
    raw = raw.strip().strip("`*\"':").strip()
    if not _FILENAME.fullmatch(raw):
        return None
    return Path(raw).name or None


def code_blocks(reply: str) -> list[CodeBlock]:
    """Fenced blocks in a reply, with the file name the model gave, if any: after the
    language (```latex answer.tex, ```latex:answer.tex, ```latex title="answer.tex") or
    on the line just before the block (**answer.tex**, `answer.tex`, File: answer.tex)."""
    blocks = []
    for m in _FENCE.finditer(reply):
        info, code = m.group(3).strip(), m.group(4)
        lang, name = "", None
        if info:
            first = re.split(r"[ :]", info, maxsplit=1)[0]
            lang = first.lower()
            rest = info[len(first) :].strip(" :")
            title = re.search(r'(?:title|file(?:name)?)\s*=\s*"?([^"\s]+)"?', rest)
            candidate = title.group(1) if title else rest.split()[0] if rest else ""
            name = _clean_name(candidate) if candidate else None
            if name is None and "." in first and lang not in EXTENSIONS:
                name, lang = _clean_name(first), first.rsplit(".", 1)[-1].lower()
        if name is None:
            before = reply[: m.start()].rstrip().rsplit("\n", 1)[-1]
            tail = _NAME_AT_END.search(before) if len(before) < 100 else None
            name = Path(tail.group(1)).name if tail else None
        blocks.append(CodeBlock(lang, code, name))
    return blocks


def default_name(block: CodeBlock, index: int, stem: str = "summon") -> str:
    """``answer.tex`` if the model named it, else ``<stem>-<n>.<ext>`` from the language."""
    if block.filename:
        return block.filename
    ext = EXTENSIONS.get(block.lang, block.lang if block.lang.isalnum() and block.lang else "txt")
    if ext in ("Dockerfile", "Makefile"):
        return ext
    return f"{stem}-{index}.{ext}"


def files_dir(configured: str | None = None) -> Path:
    """Where saved files go: ``chat.files_dir``, else Downloads/summon."""
    return Path(configured).expanduser() if configured else Path(user_downloads_dir()) / "summon"


def save_text(text: str, name: str, folder: Path) -> Path:
    """Write ``text`` to ``folder/name`` without overwriting: answer.tex, answer-2.tex, ..."""
    target = free_path(name, folder)
    target.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return target


def save_bytes(data: bytes, name: str, folder: Path) -> Path:
    """Write ``data`` to ``folder/name`` without overwriting."""
    target = free_path(name, folder)
    target.write_bytes(data)
    return target


def free_path(name: str, folder: Path) -> Path:
    """``folder/name``, or ``name-2``, ``name-3``... if taken. Only the file name of
    ``name`` is used, so it cannot point outside ``folder``."""
    safe = Path(name).name.strip() or "file.txt"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / safe
    stem, suffix = target.stem, target.suffix
    n = 2
    while target.exists():
        target = folder / f"{stem}-{n}{suffix}"
        n += 1
    return target
