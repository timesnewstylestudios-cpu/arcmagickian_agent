"""Read PDF and DOCX bytes that already sit inside the workspace.

``pypdf`` is pure Python. DOCX is a zip of XML read with the standard library,
so lxml is not imported.
"""

from __future__ import annotations

import io
import zipfile
from xml.etree import ElementTree

from arcmagickian.errors import ToolError
from arcmagickian.workspace import Workspace

_W_P = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
_W_T = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"


def read_pdf_bytes(payload: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(payload))
        parts = [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:
        raise ToolError(f"could not read PDF: {exc}") from exc
    return "\n".join(part.strip() for part in parts if part.strip())


def read_docx_bytes(payload: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            xml = archive.read("word/document.xml")
        root = ElementTree.fromstring(xml)
    except (KeyError, zipfile.BadZipFile, ElementTree.ParseError, OSError) as exc:
        raise ToolError(f"could not read DOCX: {exc}") from exc
    paragraphs = []
    for paragraph in root.iter(_W_P):
        pieces = [(node.text or "") for node in paragraph.iter(_W_T)]
        line = "".join(pieces).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def read_workspace_file(workspace: Workspace, relative: str) -> str:
    """Text, PDF, or DOCX. Other files are decoded as UTF-8 with replacement."""

    suffix = relative.rsplit(".", 1)[-1].lower() if "." in relative else ""
    if suffix == "pdf":
        return read_pdf_bytes(workspace.read_bytes(relative))
    if suffix == "docx":
        return read_docx_bytes(workspace.read_bytes(relative))
    return workspace.read_text(relative)
