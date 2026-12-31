"""PDF, DOCX, article text, and BM25 stay inside the workspace."""

import io
import zipfile

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from arcmagickian.cli import main
from arcmagickian.models import ToolCall
from arcmagickian.read.article import article_text
from arcmagickian.read.documents import read_docx_bytes, read_pdf_bytes
from arcmagickian.search.index import bm25_term, search
from arcmagickian.tools import execute_tool
from arcmagickian.workspace import Workspace


def _pdf(text: str) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.pages[0]
    fonts = DictionaryObject()
    fonts[NameObject("/F1")] = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = stream
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _docx(text: str) -> bytes:
    document = (
        "<?xml version='1.0' encoding='UTF-8'?>"
        "<w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>"
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", document)
    return buffer.getvalue()


def test_pdf_and_docx_text():
    assert "Cats hunt" in read_pdf_bytes(_pdf("Cats hunt"))
    assert read_docx_bytes(_docx("Dogs rest")) == "Dogs rest"


def test_article_prefers_prose_over_a_menu():
    html = (
        "<html><body><nav><a href='/'>Home</a> <a href='/a'>About</a></nav>"
        "<article><p>Cats hunt at dusk and then sleep in the warm kitchen until morning.</p></article>"
        "</body></html>"
    )
    text = article_text(html)
    assert "Cats hunt at dusk" in text
    assert "Home" not in text


def test_bm25_ranks_the_matching_file_and_the_tool(tmp_path):
    workspace = Workspace(tmp_path / "ws")
    workspace.write_bytes("notes/cats.pdf", _pdf("Cats hunt at dusk"), overwrite=True)
    workspace.write_bytes("notes/dogs.docx", _docx("Dogs rest in the yard"), overwrite=True)
    workspace.write_text("notes/other.txt", "A short note about nothing.")
    hits = search(workspace, "cats hunt", rebuild=True, snippets=True)
    assert hits[0]["path"] == "notes/cats.pdf"
    assert hits[0]["score"] > 0
    assert hits[0]["snippet"]
    result = execute_tool(
        workspace,
        ToolCall(id="s1", name="workspace.search", arguments={"query": "dogs", "limit": 2}),
    )
    assert result.ok is True
    assert result.data["hits"][0]["path"] == "notes/dogs.docx"
    pure = bm25_term(2, 1.2, 10, 8)
    assert pure > 0


def test_search_cli_and_sandbox(tmp_path, capsys):
    workspace = tmp_path / "ws"
    Workspace(workspace).write_text("a.txt", "cats hunt cats")
    code = main(["search", "--workspace", str(workspace), "--query", "cats", "--rebuild"])
    assert code == 0
    assert "a.txt" in capsys.readouterr().out
    try:
        Workspace(workspace).read_bytes("../secret.txt")
    except Exception as exc:
        assert "escape" in str(exc).lower() or "traversal" in str(exc).lower() or "absolute" in str(exc).lower() or ".." in str(exc)
    else:
        raise AssertionError("read_bytes left the workspace")
