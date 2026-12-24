# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
"""Turn an uploaded file into (section name, text) passages."""
import io
import re
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path

from docx import Document as DocxDocument
from docx.table import Table
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md", ".docx"}
_HEADING = re.compile(r"#{1,6}\s+(.+)")
_FENCE = re.compile(r"\s*(`{3,}|~{3,})")


class UnreadableDocument(ValueError):
    """The file holds no text we can use. The message is safe to show."""


def read_passages(content: bytes, filename: str) -> list[tuple[str, str]]:
    """Split by heading first, so each passage has a section name, then by size."""
    readers = {".pdf": _pdf_lines, ".docx": _docx_lines, ".md": _text_lines, ".txt": _text_lines}
    reader = readers.get(Path(filename).suffix.lower())
    if reader is None:
        raise UnreadableDocument("This file type is not supported.")
    try:
        lines = list(reader(content))
    except UnreadableDocument:
        raise
    except Exception as error:  # the parsers raise many unrelated types for a damaged file
        raise UnreadableDocument("The file could not be read.") from error

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    passages = []
    for section, group in groupby(lines, key=lambda line: line[0]):
        text = "\n".join(line for _, line in group).strip()
        passages += [(section, part) for part in splitter.split_text(text)]
    if not passages:
        raise UnreadableDocument("No text was found in the file.")
    return passages


def _text_lines(content: bytes) -> Iterator[tuple[str, str]]:
    text = content.decode("utf-8-sig")
    if "\x00" in text:
        raise UnreadableDocument("This is not a text file.")
    section = "General"
    fence = ""  # the marker of the code block we are inside, where "#" is not a heading
    for line in text.splitlines():
        marker = _FENCE.match(line)
        if not fence and (heading := _HEADING.match(line)):
            section = heading[1].strip()
            continue
        if marker and not fence:
            fence = marker[1]
        elif fence and line.strip().startswith(fence) and set(line.strip()) == {fence[0]}:
            fence = ""
        yield section, line


def _docx_lines(content: bytes) -> Iterator[tuple[str, str]]:
    section = "General"
    for block in DocxDocument(io.BytesIO(content)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                yield section, " | ".join(cell.text for cell in row.cells)
        elif block.style and block.style.name.startswith(("Heading", "Title")):
            section = block.text.strip() or section
        else:
            yield section, block.text


def _pdf_lines(content: bytes) -> Iterator[tuple[str, str]]:
    """A PDF has no reliable heading markup, so only its bookmarks count as headings."""
    reader = PdfReader(io.BytesIO(content))
    headings = set(_bookmark_titles(reader.outline))
    section = ""
    for number, page in enumerate(reader.pages, 1):
        for line in page.extract_text().splitlines():
            if line.strip() in headings:
                section = line.strip()
            else:
                yield section or f"Page {number}", line


def _bookmark_titles(outline: list) -> Iterator[str]:
    for item in outline:
        if isinstance(item, list):  # nested bookmarks
            yield from _bookmark_titles(item)
        else:
            yield str(item.title).strip()
