"""Offline document-indexing pipeline (Section 3.5.1): PDF text extraction with page metadata,
cleaning, and recursive chunking."""
import hashlib
import os
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .embedder import get_embedder

PAGE_NUM_ONLY = re.compile(r"^\s*([ivxlcdm]+|\d+)\s*$", re.I)
RUNNING_HEADER = re.compile(
    r"^\s*(\d+\s+(Chapter|Appendix)\b.*"            # "24 Chapter 3. Functions"
    r"|(Chapter|Appendix)\s+[\dA-Z]+\.\s.{0,60}"      # "Chapter 7. Iteration"
    r"|[\dA-Z]+\.\d+\.\s.{0,60}"                     # "4.3. Exercises" (running header has a trailing dot)
    r"|.*\b(Chapter|Appendix)\b.{0,60}\s+\d+)\s*$")
DOT_LEADER = re.compile(r"(\.\s){3,}")                  # table of contents: "Functions . . . . . 17"
INDEX_LINE = re.compile(r",\s*\d+(\s*,\s*\d+)*\s*$")   # index: "variance, 21, 43, 77"


def is_listing_page(text):
    """True for table-of-contents and index pages."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) < 15:
        return False
    hits = sum(1 for ln in lines if DOT_LEADER.search(ln) or INDEX_LINE.search(ln))
    return hits / len(lines) > 0.25


def extract_pages(path):
    """Return [(page_number, text)] using PyMuPDF, falling back to pypdf."""
    pages = []
    try:
        import pymupdf
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                pages.append((i, page.get_text("text")))
    except Exception:  # noqa: BLE001
        from pypdf import PdfReader
        reader = PdfReader(path)
        for i, page in enumerate(reader.pages, start=1):
            pages.append((i, page.extract_text() or ""))
    return pages


def clean_text(text):
    """Remove page numbers and running headers/footers, join hyphenated line breaks, tidy whitespace."""
    lines = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    # drop page-number-only lines and short running headers at the top/bottom of the page
    for _ in range(4):
        while lines and (not lines[0].strip() or PAGE_NUM_ONLY.match(lines[0]) or RUNNING_HEADER.match(lines[0])):
            lines.pop(0)
        while lines and (not lines[-1].strip() or PAGE_NUM_ONLY.match(lines[-1])):
            lines.pop()
    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_splitter(chunk_size=None, chunk_overlap=None):
    emb = get_embedder()
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or config.CHUNK_SIZE,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP,
        length_function=emb.count_tokens,
        separators=config.SEPARATORS,
        keep_separator=True,
    )


def chunk_document(path, chunk_size=None, chunk_overlap=None, min_tokens=15):
    """Split one PDF into chunks. Each chunk keeps Metadata_i = {chunk_id, source_file, page_number, chunk_index}."""
    splitter = make_splitter(chunk_size, chunk_overlap)
    source = os.path.basename(path)
    emb = get_embedder()
    chunks = []
    idx = 0
    for page_no, raw in extract_pages(path):
        if is_listing_page(raw):
            continue
        text = clean_text(raw)
        if not text:
            continue
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if emb.count_tokens(piece) < min_tokens:
                continue
            chunk_id = hashlib.md5(f"{source}|{page_no}|{idx}".encode()).hexdigest()[:16]
            chunks.append({
                "id": chunk_id,
                "text": piece,
                "metadata": {"chunk_id": chunk_id, "source_file": source, "page_number": page_no,
                             "chunk_index": idx},
            })
            idx += 1
    return chunks
