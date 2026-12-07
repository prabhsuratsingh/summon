"""/edit: find/replace edits from the model, applied to text and Word documents."""

import io
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import httpx2
import pytest
from chat_fakes import FakeServer, sse
from rich.console import Console

from summon.chat import edit
from summon.chat.edit import Change
from summon.chat.repl import ChatApp, split_edit_arg
from summon.chat.session import ChatSession
from summon.core import config
from summon.core.errors import SummonError

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

# --------------------------------------------------------------------------- parsing


def test_blocks_parse_with_fences_aliases_and_empty_replacements() -> None:
    reply = (
        "I fixed two things.\n\n```\n<<<<<<< FIND\nteh cat\n=======\nthe cat\n>>>>>>> REPLACE\n"
        "```\n\n<<<<<<< SEARCH\ndelete me\n=======\n>>>>>>> REPLACE\n"
    )
    assert edit.parse_changes(reply) == [Change("teh cat", "the cat"), Change("delete me", "")]
    assert edit.parse_changes("no edits here") == []


def test_changes_apply_exactly_or_ignoring_rewrapped_whitespace() -> None:
    text = "One fish.\nTwo   fish,\n  red fish.\nOne fish."
    new, out = edit.apply_changes(
        text,
        [
            Change("Two fish, red fish.", "Blue fish."),  # re-wrapped by the model
            Change("One fish.", "x"),  # twice in the text
            Change("green fish", "y"),  # not there
        ],
    )
    assert new == "One fish.\nBlue fish.\nOne fish."
    assert out.applied == 1
    assert "found 2 times" in out.failed[0] and "not in the document" in out.failed[1]


def test_a_reply_with_the_whole_document_is_used_as_is() -> None:
    current = "line one\nline two\nline three"
    reply = "Here it is:\n```latex\nline one\nline 2\nline three\n```"
    assert edit.whole_document(reply, current) == "line one\nline 2\nline three"
    assert edit.whole_document("```\nshort\n```", current) is None


def test_edit_arguments_split_path_and_request(tmp_path: Path) -> None:
    doc = tmp_path / "my notes.md"
    doc.write_text("x", encoding="utf-8")
    assert split_edit_arg(f"{doc} fix the typos") == (str(doc), "fix the typos")
    assert split_edit_arg(f'"{doc}" shorten it') == (str(doc), "shorten it")
    assert split_edit_arg("missing.tex") == ("missing.tex", "")


# --------------------------------------------------------------------------- text files


def test_text_files_keep_their_line_endings_and_encoding(tmp_path: Path) -> None:
    path = tmp_path / "paper.tex"
    path.write_bytes(b"\xef\xbb\xbf\\section{Intro}\r\nHello wrld.\r\n")
    doc = edit.open_document(path)
    assert doc.text == "\\section{Intro}\nHello wrld.\n" and doc.kind == "text"
    new, _ = edit.apply_changes(doc.text, [Change("wrld", "world")])
    doc.update(new)
    assert doc.render() == b"\xef\xbb\xbf\\section{Intro}\r\nHello world.\r\n"
    assert doc.saved_name() == "paper-edited.tex"
    assert doc.undo() and not doc.changed


def test_pdfs_are_refused_with_a_way_forward(tmp_path: Path) -> None:
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(SummonError, match="cannot be edited in place") as info:
        edit.open_document(tmp_path / "a.pdf")
    assert "/attach" in (info.value.hint or "")


# --------------------------------------------------------------------------- Word


def para(text: str, style: str = "", bold_tail: str = "") -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    tail = f"<w:r><w:rPr><w:b/></w:rPr><w:t>{bold_tail}</w:t></w:r>" if bold_tail else ""
    return (
        f'<w:p w14:paraId="1A2B">{ppr}<w:r><w:t xml:space="preserve">{text}</w:t></w:r>{tail}</w:p>'
    )


IMAGE = (
    "<w:p><w:r><w:t>Figure: </w:t></w:r><w:r><w:drawing><wp:inline>IMG</wp:inline>"
    "</w:drawing></w:r><w:r><w:t>a cat</w:t></w:r></w:p>"
)
TEXTBOX = (
    "<w:p><w:r><w:t>Outer </w:t></w:r><w:r><w:pict><w:txbxContent><w:p><w:r><w:t>boxed</w:t>"
    "</w:r></w:p></w:txbxContent></w:pict></w:r></w:p>"
)
TABLE = "<w:tbl><w:tr><w:tc><w:tcPr/>" + para("Cell text") + "</w:tc></w:tr></w:tbl>"


def make_docx(path: Path, body: str) -> bytes:
    xml = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:document {W} '
        'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
        f'<w:body>{body}<w:sectPr><w:pgSz w:w="12240"/></w:sectPr></w:body></w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", xml)
        z.writestr("word/styles.xml", "<styles>keep me</styles>")
        z.writestr("word/media/image1.png", b"\x89PNG fake")
    path.write_bytes(buf.getvalue())
    return buf.getvalue()


def document_xml(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return z.read("word/document.xml").decode("utf-8")


def test_word_paragraphs_become_lines(tmp_path: Path) -> None:
    body = para("Title", "Heading1") + para("Some text with ", bold_tail="bold") + IMAGE
    body += TEXTBOX + TABLE + "<w:p/>"
    make_docx(tmp_path / "r.docx", body)
    doc = edit.open_document(tmp_path / "r.docx")
    assert doc.kind == "docx"
    assert doc.text.split("\n") == [
        "Title",
        "Some text with bold",
        "Figure: a cat",
        "Outer boxed",
        "Cell text",
        "",
    ]


def test_word_edits_keep_everything_they_do_not_touch(tmp_path: Path) -> None:
    body = para("Title", "Heading1") + para("Teh first paragraph.") + IMAGE + TABLE
    original = make_docx(tmp_path / "r.docx", body)
    doc = edit.open_document(tmp_path / "r.docx")
    new, out = edit.apply_changes(
        doc.text,
        [
            Change("Teh first paragraph.", "The first paragraph.\nA new paragraph & more."),
            Change("a cat", "a dog"),
        ],
    )
    assert out.applied == 2
    doc.update(new)
    data = doc.render()
    xml = document_xml(data)
    ET.fromstring(xml)  # still well-formed
    assert para("Title", "Heading1") in xml  # untouched: byte for byte
    assert TABLE in xml
    assert "<w:drawing><wp:inline>IMG</wp:inline></w:drawing>" in xml  # the image stays
    assert "a dog" in xml and "a cat" not in xml
    assert "A new paragraph &amp; more." in xml
    assert xml.count('w14:paraId="1A2B"') == 3  # the new paragraph got no duplicate id
    with zipfile.ZipFile(io.BytesIO(data)) as z, zipfile.ZipFile(io.BytesIO(original)) as o:
        assert z.read("word/styles.xml") == o.read("word/styles.xml")
        assert z.read("word/media/image1.png") == o.read("word/media/image1.png")
    (tmp_path / "out.docx").write_bytes(data)
    assert edit.open_document(tmp_path / "out.docx").text == new


def test_a_changed_word_paragraph_keeps_its_style_and_first_run_format(tmp_path: Path) -> None:
    make_docx(tmp_path / "r.docx", para("Old heading", "Heading1", bold_tail=" bold"))
    doc = edit.open_document(tmp_path / "r.docx")
    doc.update("New\theading")
    xml = document_xml(doc.render())
    assert '<w:pStyle w:val="Heading1"/>' in xml
    assert (
        '<w:t xml:space="preserve">New</w:t><w:tab/><w:t xml:space="preserve">heading</w:t>' in xml
    )
    assert "bold" not in xml  # the other run's text is gone (its formatting with it)


def test_deleting_the_only_paragraph_of_a_table_cell_empties_it(tmp_path: Path) -> None:
    make_docx(tmp_path / "r.docx", para("Keep") + TABLE)
    doc = edit.open_document(tmp_path / "r.docx")
    doc.update("Keep")
    xml = document_xml(doc.render())
    ET.fromstring(xml)
    assert "<w:tc><w:tcPr/><w:p" in xml and "Cell text" not in xml


# --------------------------------------------------------------------------- the command


def make_chat(replies: list[Any]) -> tuple[ChatApp, FakeServer, io.StringIO]:
    buf = io.StringIO()
    server = FakeServer(replies)
    session = ChatSession(client=server.client(), model="Qwen/Q", context=16384, persist=False)
    return ChatApp(Console(file=buf, width=120, color_system=None), session), server, buf


def block(find: str, replace: str) -> str:
    return f"<<<<<<< FIND\n{find}\n=======\n{replace}\n>>>>>>> REPLACE"


def test_edit_applies_changes_shows_a_diff_and_saves_a_copy(tmp_path: Path) -> None:
    config.set_value("chat.files_dir", str(tmp_path / "out"))
    src = tmp_path / "essay.md"
    src.write_text("# Essay\n\nTeh start.\n\nThe end.\n", encoding="utf-8")
    chat, server, out = make_chat(
        [
            sse(["Fixed the typo.\n\n", block("Teh start.", "The start.")]),
            sse([block("The end.", "The very end.")]),
        ]
    )
    chat.handle(f"/edit {src} fix the typo")
    sent = server.requests[0]["messages"][-1]["content"]
    assert sent.startswith('<document name="essay.md" version="1">\n# Essay')
    assert "Change request for essay.md: fix the typo" in sent and "<<<<<<< FIND" in sent
    text = out.getvalue()
    assert "-Teh start." in text and "+The start." in text
    assert "Applied 1 of 1 change(s)." in text

    chat.handle("make the ending stronger")  # a plain message: the next change request
    history = server.requests[1]["messages"]
    assert "[essay.md, version 1: sent in full earlier]" in history[1]["content"]
    assert history[-1]["content"].startswith('<document name="essay.md" version="2">')
    assert "The start." in history[-1]["content"]

    chat.handle("/save")
    saved = tmp_path / "out" / "essay-edited.md"
    assert saved.read_text(encoding="utf-8") == "# Essay\n\nThe start.\n\nThe very end.\n"
    assert src.read_text(encoding="utf-8").startswith("# Essay\n\nTeh start.")  # untouched

    chat.handle("/edit undo")
    assert chat.editing is not None and "The very end." not in chat.editing.text
    chat.handle("/edit done")
    assert chat.editing is None


def test_failed_edits_are_named_and_retry_takes_back_changes(tmp_path: Path) -> None:
    src = tmp_path / "a.txt"
    src.write_text("alpha\nbeta\n", encoding="utf-8")
    chat, _, out = make_chat(
        [
            sse([block("alpha", "ALPHA"), "\n", block("gamma", "x")]),
            sse([block("alpha", "Alpha")]),
        ]
    )
    chat.handle(f"/edit {src} capitalise")
    assert "Change 2 ('gamma'): not in the document" in out.getvalue()
    assert chat.editing is not None and chat.editing.text == "ALPHA\nbeta\n"
    chat.handle("/retry")
    assert chat.editing.text == "Alpha\nbeta\n"  # applied to the original, not on top


def test_a_reply_without_edits_leaves_the_document_alone(tmp_path: Path) -> None:
    src = tmp_path / "a.txt"
    src.write_text("alpha\n", encoding="utf-8")
    chat, _, out = make_chat([sse(["Which part should I change?"])])
    chat.handle(f"/edit {src} improve it")
    assert "a.txt was not changed. The model did not reply with any edits." in out.getvalue()
    with pytest.raises(SummonError, match="No changes"):
        chat._save("")


def test_edit_refuses_documents_too_long_for_the_context(tmp_path: Path) -> None:
    src = tmp_path / "big.txt"
    src.write_text("word " * 30000, encoding="utf-8")
    chat, server, out = make_chat([])
    chat.handle(f"/edit {src}")
    assert "too long for this model's context" in out.getvalue()
    assert chat.editing is None and server.requests == []


def test_a_small_word_change_keeps_the_formatting_of_untouched_words(tmp_path: Path) -> None:
    make_docx(tmp_path / "r.docx", para("Revenue grew by ", bold_tail="12 percent") + para("x"))
    doc = edit.open_document(tmp_path / "r.docx")
    doc.update(doc.text.replace("grew", "rose").replace("12", "15"))
    xml = document_xml(doc.render())
    assert '<w:t xml:space="preserve">Revenue rose by </w:t>' in xml
    assert '<w:rPr><w:b/></w:rPr><w:t xml:space="preserve">15 percent</w:t>' in xml


def test_a_new_paragraph_goes_after_the_one_before_it_not_into_a_table(tmp_path: Path) -> None:
    make_docx(tmp_path / "r.docx", para("Last bullet", "ListBullet") + TABLE)
    doc = edit.open_document(tmp_path / "r.docx")
    doc.update(doc.text.replace("Last bullet", "Last bullet\nNew bullet"))
    xml = document_xml(doc.render())
    assert xml.index("New bullet") < xml.index("<w:tbl>")
    assert xml.count('<w:pStyle w:val="ListBullet"/>') == 2


def test_loose_markers_and_a_missing_closing_line_still_parse() -> None:
    reply = "<<< FIND\nteh\n===\nthe\n>>> REPLACE\n<<<<<<< SEARCH\nfoo\n=======\nbar\n"
    assert edit.parse_changes(reply) == [Change("teh", "the"), Change("foo", "bar")]


def test_a_cut_off_rewrite_is_not_used() -> None:
    current = "\\begin{document}\nIntro text here.\nMore text.\n\\end{document}"
    cut = "Here:\n```latex\n\\begin{document}\nIntro text, reworded.\nMore"
    assert edit.whole_document(cut, current) is None
    assert "stops before the end" in edit.why_nothing(cut, current)
    ended = cut + " text.\n\\end{document}\n"  # open fence, but the document's own ending
    assert edit.whole_document(ended, current) is not None


def test_the_rules_allow_a_full_rewrite_when_most_of_it_changes() -> None:
    assert "complete new document in one fenced code block" in edit.EDIT_RULES


def test_an_unmarked_rewrite_explains_itself(tmp_path: Path) -> None:
    src = tmp_path / "a.tex"
    src.write_text("Some text that is long enough.\n" * 20, encoding="utf-8")
    chat, _, out = make_chat([sse(["Some text, reworded, long enough.\n" * 20])])
    chat.handle(f"/edit {src} reword it")
    text = out.getvalue()
    assert "a.tex was not changed." in text and "without marking where it starts" in text
    assert "Small models" in text


# --------------------------------------------------------------------------- long documents


def test_long_documents_split_between_paragraphs_and_join_back() -> None:
    text = "".join(f"Paragraph {i}. " + "words " * 150 + "\n\n" for i in range(30))
    parts = edit.split_parts(text, "text", target_tokens=500)
    assert len(parts) > 3 and "".join(parts) == text
    assert all(p.endswith("\n\n") for p in parts)
    lines = "".join(f"line {i}\n" for i in range(2000))  # code: no blank lines
    code_parts = edit.split_parts(lines, "text", target_tokens=500)
    assert len(code_parts) > 3 and "".join(code_parts) == lines


def test_a_part_reply_is_applied_to_that_part_only() -> None:
    part = "\nAlpha beta.\nGamma delta.\n\n"
    new, out = edit.apply_part(part, block("Alpha beta.", "Alpha Beta."), "stop")
    assert new == "\nAlpha Beta.\nGamma delta.\n\n" and out.applied == 1
    assert edit.apply_part(part, "NO CHANGES", "stop") == (part, edit.Outcome())
    rewrite = "```latex\nAlpha, beta.\nGamma, delta.\n```"
    new, out = edit.apply_part(part, rewrite, "stop")
    assert new == "\nAlpha, beta.\nGamma, delta.\n\n" and out.whole  # blank lines kept


def test_a_cut_off_part_reply_never_applies_half_a_change() -> None:
    part = "One.\nTwo.\n"
    reply = block("One.", "1.") + "\n<<<<<<< FIND\nTwo.\n=======\nTw"
    new, out = edit.apply_part(part, reply, "length")
    assert new == "1.\nTwo.\n" and out.applied == 1
    new, out = edit.apply_part(part, "```\nOne!\nTwo!\n```", "length")
    assert new == part and out.failed == ["its reply was cut off"]


def completion_for(content_by_marker: dict[str, str]) -> Any:
    """A server for parallel part requests: answers by which marker the part holds."""

    def answer(body: dict[str, Any]) -> httpx2.Response:
        text = body["messages"][0]["content"]
        found = [c for m, c in content_by_marker.items() if m in text]  # a part may hold two
        content = "\n".join(found) or "NO CHANGES"
        return httpx2.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    return answer


def test_a_long_document_is_edited_in_parts_at_once(tmp_path: Path) -> None:
    config.set_value("chat.files_dir", str(tmp_path / "out"))
    filler = "Some sentence that is here to fill the part. " * 60
    sections = [f"\\section{{S{i}}}\nMARKER{i} teh text.\n\n{filler}\n\n" for i in range(6)]
    src = tmp_path / "paper.tex"
    src.write_text("".join(sections), encoding="utf-8")
    answers = {
        f"MARKER{i}": block(f"MARKER{i} teh text.", f"MARKER{i} the text.") for i in range(5)
    }  # the last part needs no changes
    server = FakeServer([completion_for(answers)] * 20)
    chat, _, out = make_chat([])
    chat.session.client = server.client()
    chat.handle(f"/edit {src} fix the typos")
    assert chat.editing is not None and not chat.session.think
    chat.handle("fix the typos")
    text = out.getvalue()
    assert "edits it in" in text and "parts at once" in text
    assert "no changes needed" in text
    assert all(r["chat_template_kwargs"] == {"enable_thinking": False} for r in server.requests)
    assert chat.editing.text.count("the text.") == 5 and "MARKER5 teh text." in chat.editing.text
    assert chat.session.messages[-1]["content"].startswith("Edited paper.tex in")
    chat.handle("/save")
    assert (tmp_path / "out" / "paper-edited.tex").read_text(encoding="utf-8").count(
        "the text"
    ) == 5
    chat.handle("/edit done")
    assert chat.session.think
