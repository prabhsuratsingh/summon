"""Files in (/attach) and out (/save) of a chat."""

import io
import zipfile
from pathlib import Path
from typing import Any

import pytest
from chat_fakes import FakeServer, sse
from rich.console import Console

from summon.chat import files
from summon.chat.repl import ChatApp, split_paths
from summon.chat.session import ChatSession
from summon.core import config
from summon.core.errors import SummonError

LATEX_REPLY = """Here it is:

```latex answer.tex
\\documentclass{article}
\\begin{document}
$\\int_0^3 x^2\\,dx = 9$
\\end{document}
```
"""

TWO_FILES = """**plot.py**
```python
print(1)
```

```bash
ls -la
```
"""


# --------------------------------------------------------------------------- reading


def test_text_and_code_files_are_read_as_they_are(tmp_path: Path) -> None:
    p = tmp_path / "notes.md"
    p.write_text("# Notes\nhello", encoding="utf-8")
    att = files.read_attachment(p)
    assert (att.name, att.text, att.kind) == ("notes.md", "# Notes\nhello", "text")
    u16 = tmp_path / "w.txt"
    u16.write_text("héllo", encoding="utf-16")
    assert files.read_attachment(u16).text == "héllo"
    assert files.read_attachment(f'"{p}"').name == "notes.md"  # quotes from drag-and-drop


def test_images_binaries_and_missing_files_are_refused(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"\x89PNG\r\n")
    (tmp_path / "a.bin").write_bytes(b"\x00\x01\x02" * 100)
    with pytest.raises(SummonError, match="is an image"):
        files.read_attachment(tmp_path / "a.png")
    with pytest.raises(SummonError, match="binary"):
        files.read_attachment(tmp_path / "a.bin")
    with pytest.raises(SummonError, match="No such file"):
        files.read_attachment(tmp_path / "nope.txt")


def test_docx_text_is_extracted(tmp_path: Path) -> None:
    p = tmp_path / "report.docx"
    xml = (
        "<w:document><w:body><w:p><w:r><w:t>Q3 &amp; Q4 report</w:t></w:r></w:p>"
        '<w:p><w:r><w:t xml:space="preserve">Revenue </w:t></w:r><w:r><w:t>grew.</w:t>'
        "</w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("word/document.xml", xml)
    att = files.read_attachment(p)
    assert att.kind == "docx" and att.text == "Q3 & Q4 report\nRevenue grew."


def _pdf(text: str) -> bytes:
    """A minimal one-page PDF with ``text`` (enough for pypdf to extract)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    )
    return out.getvalue()


def test_pdf_text_is_extracted_with_page_markers(tmp_path: Path) -> None:
    p = tmp_path / "paper.pdf"
    p.write_bytes(_pdf("Attention is all you need"))
    att = files.read_attachment(p)
    assert att.kind == "pdf" and "[page 1]" in att.text and "Attention is all you need" in att.text


def test_attachments_wrap_the_message_and_collapse_for_display() -> None:
    att = files.Attachment("a.txt", "alpha", "text")
    content = files.with_attachments("Summarise it", [att])
    assert content == '<document name="a.txt">\nalpha\n</document>\n\nSummarise it'
    assert files.collapse_attachments(content) == "[attached: a.txt]\nSummarise it"
    assert files.with_attachments("", [att]).endswith("Please read the attached document(s).")
    assert files.with_attachments("hi", []) == "hi"


def test_an_existing_path_with_spaces_is_one_file(tmp_path: Path) -> None:
    folder = tmp_path / "Jane Doe"
    folder.mkdir()
    (folder / "a b.txt").write_text("x", encoding="utf-8")
    assert split_paths(str(folder / "a b.txt")) == [str(folder / "a b.txt")]


def test_attach_paths_keep_windows_backslashes() -> None:
    assert split_paths(r'C:\docs\a.pdf "D:\my files\b.txt"') == [
        r"C:\docs\a.pdf",
        r"D:\my files\b.txt",
    ]


# --------------------------------------------------------------------------- finding files


def test_code_blocks_find_names_in_all_the_usual_places() -> None:
    reply = (
        "```latex answer.tex\nA\n```\n\n"
        '```python title="app.py"\nB\n```\n\n'
        "```yaml:config.yaml\nC\n```\n\n"
        "File: `src/main.rs`\n```rust\nD\n```\n\n"
        "Works since version 1.0.\n```bash\nE\n```\n\n"
        "~~~\nF\n~~~\n"
    )
    found = [(b.lang, b.filename, b.code) for b in files.code_blocks(reply)]
    assert found == [
        ("latex", "answer.tex", "A"),
        ("python", "app.py", "B"),
        ("yaml", "config.yaml", "C"),
        ("rust", "main.rs", "D"),
        ("bash", None, "E"),  # "1.0." is not a file name
        ("", None, "F"),
    ]


def test_default_names_come_from_the_language() -> None:
    assert files.default_name(files.CodeBlock("latex", "x", None), 1, "chat-7") == "chat-7-1.tex"
    assert files.default_name(files.CodeBlock("", "x", None), 2, "s") == "s-2.txt"
    assert files.default_name(files.CodeBlock("dockerfile", "x", None), 1) == "Dockerfile"
    assert files.default_name(files.CodeBlock("py", "x", "keep.py"), 1) == "keep.py"


def test_saving_never_overwrites(tmp_path: Path) -> None:
    first = files.save_text("one", "answer.tex", tmp_path)
    second = files.save_text("two", "answer.tex", tmp_path)
    assert (first.name, second.name) == ("answer.tex", "answer-2.tex")
    assert first.read_text(encoding="utf-8") == "one\n"
    assert files.save_text("x", "../../evil.sh", tmp_path).parent == tmp_path  # no escaping


# --------------------------------------------------------------------------- in the chat


def chat_app(replies: list[bytes]) -> tuple[ChatApp, FakeServer, io.StringIO]:
    server = FakeServer(replies)
    session = ChatSession(client=server.client(), model="m", context=8192, persist=False)
    out = io.StringIO()
    return ChatApp(Console(file=out, width=120), session), server, out


def test_attach_then_send_includes_the_document(tmp_path: Path) -> None:
    doc = tmp_path / "data.csv"
    doc.write_text("a,b\n1,2", encoding="utf-8")
    app, server, out = chat_app([sse(["Two columns."])])
    app.handle(f"/attach {doc}")
    app.handle("/attach")
    app.handle("What columns are there?")
    sent = server.requests[0]["messages"][-1]["content"]
    assert '<document name="data.csv">\na,b\n1,2\n</document>' in sent
    assert sent.endswith("What columns are there?")
    assert app.attachments == []  # used once
    assert "Attached" in out.getvalue() and "Sending with data.csv" in out.getvalue()


def test_system_prompt_asks_for_named_files() -> None:
    app, server, _ = chat_app([sse(["ok"])])
    app.handle("hi")
    assert files.FILE_HINT in server.requests[0]["messages"][0]["content"]


def out_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "out"  # tmp_path also holds the test's config and database
    config.set_value("chat.files_dir", str(folder))
    return folder


def test_save_the_only_file_and_note_it_after_the_reply(tmp_path: Path) -> None:
    tmp_path = out_dir(tmp_path)
    app, _, out = chat_app([sse([LATEX_REPLY])])
    app.handle("make a latex file of that")
    assert "Files in this reply: answer.tex" in out.getvalue()
    app.handle("/save")
    saved = tmp_path / "answer.tex"
    assert saved.read_text(encoding="utf-8").startswith("\\documentclass{article}")
    app.handle("/save mine.tex")  # a name for the only file
    assert (tmp_path / "mine.tex").exists()


def test_save_with_several_files(tmp_path: Path) -> None:
    tmp_path = out_dir(tmp_path)
    app, _, out = chat_app([sse([TWO_FILES])])
    app.handle("two files please")
    app.handle("/save")
    assert "1. plot.py" in out.getvalue() and "/save all" in out.getvalue()
    assert not tmp_path.exists()  # listing only
    app.handle("/save 2 list.sh")
    assert (tmp_path / "list.sh").read_text(encoding="utf-8") == "ls -la\n"
    app.handle("/save all")
    assert (tmp_path / "plot.py").exists()
    app.handle("/save reply notes.md")
    assert (tmp_path / "notes.md").read_text(encoding="utf-8").startswith("**plot.py**")


def test_save_errors_are_helpful(tmp_path: Path) -> None:
    tmp_path = out_dir(tmp_path)
    app, _, out = chat_app([sse(["Just text."])])
    app.handle("/save")
    assert "Nothing to save yet" in out.getvalue()
    app.handle("hello")
    app.handle("/save")
    assert "No files in the last reply" in out.getvalue() and "/save reply" in out.getvalue()
    app.handle("/save 3")
    assert not tmp_path.exists()


def test_files_dir_defaults_to_downloads(monkeypatch: Any) -> None:
    assert files.files_dir(None).name == "summon"
    assert files.files_dir("~/x").name == "x"
