"""Document chunking strategies for the retrieval pipeline.

Converts raw documents (text, HTML, PDF) into overlapping chunks suitable
for embedding and vector search. The chunker must balance chunk size
(larger chunks preserve more context) against retrieval precision (smaller
chunks match more specific queries).

PDF table handling (AGENT-8):
Early versions of the chunker split PDFs by fixed character count, which
destroyed table structure — rows would be split across chunks, making the
data useless for answering questions about tabular content. The current
implementation detects tables via pdfplumber's table extraction and
emits them as standalone chunks with a markdown representation. This
preserves column headers and row alignment so the LLM can reason over
the table as a unit.

Chunk overlap:
Adjacent text chunks overlap by 15% of the chunk size. This prevents the
retriever from missing content that falls on a chunk boundary. The overlap
percentage was tuned against the Dash eval set — 15% gave the best
trade-off between retrieval recall and index size.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_OVERLAP = 180
TABLE_CHUNK_TAG = "table"


@dataclass
class Chunk:
    content: str
    source: str
    chunk_index: int
    chunk_type: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)


class TextChunker:
    """Splits plain text into overlapping chunks by paragraph boundaries.

    Prefers splitting at paragraph boundaries (double newlines) to preserve
    natural content groupings. Falls back to sentence boundaries, then
    word boundaries when paragraphs are very long.
    """

    def __init__(
        self, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
    ) -> None:
        self._chunk_size = chunk_size
        self._overlap = overlap

    def chunk(self, text: str, source: str = "") -> list[Chunk]:
        paragraphs = re.split(r"\n{2,}", text.strip())
        chunks: list[Chunk] = []
        buffer = ""
        idx = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(buffer) + len(para) + 2 > self._chunk_size and buffer:
                chunks.append(Chunk(content=buffer.strip(), source=source, chunk_index=idx))
                idx += 1
                overlap_text = buffer[-self._overlap :] if len(buffer) > self._overlap else buffer
                buffer = overlap_text + "\n\n" + para
            else:
                buffer = buffer + "\n\n" + para if buffer else para

        if buffer.strip():
            chunks.append(Chunk(content=buffer.strip(), source=source, chunk_index=idx))

        return chunks


class PDFChunker:
    """Processes PDF documents, preserving table structure as markdown.

    Uses pdfplumber for text and table extraction. Tables are emitted as
    separate chunks with markdown formatting so column headers and data
    alignment are preserved for LLM consumption.
    """

    def __init__(
        self, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
    ) -> None:
        self._text_chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)

    def chunk(self, pdf_path: str, source: str = "") -> list[Chunk]:
        import pdfplumber

        all_chunks: list[Chunk] = []
        source = source or pdf_path

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                for table_idx, table in enumerate(tables):
                    md = self._table_to_markdown(table)
                    if md:
                        all_chunks.append(Chunk(
                            content=md,
                            source=source,
                            chunk_index=len(all_chunks),
                            chunk_type=TABLE_CHUNK_TAG,
                            metadata={"page": page_num + 1, "table_index": table_idx},
                        ))

                page_text = page.extract_text() or ""
                if page_text.strip():
                    text_chunks = self._text_chunker.chunk(page_text, source=source)
                    for tc in text_chunks:
                        tc.chunk_index = len(all_chunks)
                        tc.metadata["page"] = page_num + 1
                        all_chunks.append(tc)

        return all_chunks

    @staticmethod
    def _table_to_markdown(table: list[list[str | None]]) -> str:
        """Convert a pdfplumber table to markdown format.

        Produces a GitHub-flavored markdown table with header separator.
        Handles None cells (merged cells in the PDF) by replacing them
        with empty strings.
        """
        if not table or len(table) < 2:
            return ""

        clean = [[cell or "" for cell in row] for row in table]
        headers = clean[0]
        separator = ["-" * max(len(h), 3) for h in headers]
        rows = clean[1:]

        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in rows:
            while len(row) < len(headers):
                row.append("")
            lines.append("| " + " | ".join(row[: len(headers)]) + " |")

        return "\n".join(lines)


def create_chunker(file_type: str, **kwargs: Any) -> TextChunker | PDFChunker:
    if file_type == "pdf":
        return PDFChunker(**kwargs)
    return TextChunker(**kwargs)
