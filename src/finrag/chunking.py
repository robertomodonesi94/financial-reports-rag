"""Turn the text of each PDF page into overlapping word-window chunks that remember their page."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass
class Chunk:
    id: str          # "<doc_id>#p<page>-<position>"
    doc_id: str
    title: str
    page: int        # zero-based PDF page, the same convention as FinanceBench evidence
    text: str
    position: int    # position inside the page

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(text: str) -> str:
    text = re.sub(r"-\n(?=\w)", "", text)        # undo line-break hyphenation
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_lines(text: str) -> list[str]:
    """Like clean_text, but keeps one entry per line (table rows must stay on their own line)."""
    text = re.sub(r"-\n(?=[a-z])", "", text)        # undo line-break hyphenation of words
    lines = [re.sub(r"[ \t\f\v\r]+", " ", ln).strip() for ln in text.split("\n")]
    return [ln for ln in lines if ln]


_YEAR = re.compile(r"\b(?:19|20)\d\d\b")


def page_header(lines: list[str], max_lines: int = 8) -> str:
    """Title and column-years line at the top of a page, e.g. 'Consolidated Balance Sheet | As of June 30, 2020 2019'.
    Repeated at the start of the page's later chunks, so a table row is never separated from its years."""
    top = [ln for ln in lines[:max_lines] if not ln.lower().startswith("table of contents")]
    years = next((ln for ln in top if len(_YEAR.findall(ln)) >= 2 and len(ln) <= 120), "")
    title = next((ln for ln in top if re.search(r"[A-Za-z]{4}", ln) and ln != years and len(ln) <= 100), "")
    return " | ".join(x for x in (title, years) if x)


def make_chunks(doc_id: str, title: str, text: str, size: int = 220, overlap: int = 40, page: int = 0,
                header: str = "") -> list[Chunk]:
    """Overlapping windows of `size` words. Line breaks are kept; `header` is prepended to every chunk but the first."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    words: list[tuple[str, bool]] = []          # (word, ends a line)
    for ln in clean_lines(text):
        parts = ln.split(" ")
        words.extend((w, i == len(parts) - 1) for i, w in enumerate(parts) if w)
    if not words:
        return []
    step = size - overlap
    chunks: list[Chunk] = []
    for pos, start in enumerate(range(0, len(words), step)):
        piece = words[start:start + size]
        body = "".join(w + ("\n" if end else " ") for w, end in piece).strip()
        if pos > 0 and header:
            body = f"[{header}]\n{body}"
        chunks.append(Chunk(id=f"{doc_id}#p{page}-{pos}", doc_id=doc_id, title=title, page=page, text=body, position=pos))
        if start + size >= len(words):
            break
    return chunks


def chunk_pages(doc_id: str, title: str, pages: list[str], size: int = 220, overlap: int = 40) -> list[Chunk]:
    """Chunk a document page by page. Chunks never cross a page boundary, so retrieval can be scored per page."""
    out: list[Chunk] = []
    for page, text in enumerate(pages):
        out.extend(make_chunks(doc_id, title, text, size, overlap, page=page, header=page_header(clean_lines(text))))
    return out
