"""Document ingestion, text extraction, and chunking for PDF and CSV files."""

import io
from pathlib import Path
from typing import Iterable

import pandas as pd
import pymupdf

from src.schemas import DocumentChunk, DocumentInventoryItem, IngestionResult

SUPPORTED_EXTENSIONS = {".pdf", ".csv"}


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks while preferring word boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_back = chunk_overlap

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start + chunk_size // 3:
                end = space_idx

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break

        next_start = max(start + 1, end - step_back)
        if next_start < len(cleaned) and cleaned[next_start - 1] != " ":
            space_after = cleaned.find(" ", next_start)
            if space_after != -1 and space_after < end:
                next_start = space_after + 1
        start = next_start

    return chunks


def _extract_pdf(
    filename: str,
    data: bytes,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[DocumentInventoryItem, list[DocumentChunk]]:
    """Extract page-level text and traceable chunks from a PDF byte buffer."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        return (
            DocumentInventoryItem(
                filename=filename,
                file_type="pdf",
                status="unreadable",
                size_bytes=len(data),
                error=f"Failed to read PDF: {exc}",
            ),
            [],
        )

    chunks: list[DocumentChunk] = []
    page_count = len(doc)
    chunk_counter = 0

    try:
        for page_idx in range(page_count):
            page_num = page_idx + 1
            page_text = doc[page_idx].get_text("text") or ""
            for piece in chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                chunk_counter += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{filename}::p{page_num}::c{chunk_counter}",
                        source=filename,
                        file_type="pdf",
                        text=piece,
                        chunk_index=chunk_counter,
                        page=page_num,
                        metadata={"page": page_num, "total_pages": page_count},
                    )
                )
    finally:
        doc.close()

    if not chunks:
        return (
            DocumentInventoryItem(
                filename=filename,
                file_type="pdf",
                status="empty",
                size_bytes=len(data),
                pages=page_count,
                error="No extractable text found in PDF.",
            ),
            [],
        )

    summary = chunks[0].text[:200]
    return (
        DocumentInventoryItem(
            filename=filename,
            file_type="pdf",
            status="processed",
            size_bytes=len(data),
            pages=page_count,
            chunk_count=len(chunks),
            summary=summary,
        ),
        chunks,
    )


def _extract_csv(
    filename: str,
    data: bytes,
    chunk_size: int,
    rows_per_chunk: int,
) -> tuple[DocumentInventoryItem, list[DocumentChunk]]:
    """Extract structured rows and traceable chunks from a CSV byte buffer."""
    try:
        df = pd.read_csv(io.BytesIO(data))
    except pd.errors.EmptyDataError:
        return (
            DocumentInventoryItem(
                filename=filename,
                file_type="csv",
                status="empty",
                size_bytes=len(data),
                error="CSV file is empty.",
            ),
            [],
        )
    except Exception as exc:
        return (
            DocumentInventoryItem(
                filename=filename,
                file_type="csv",
                status="unreadable",
                size_bytes=len(data),
                error=f"Failed to read CSV: {exc}",
            ),
            [],
        )

    columns = [str(col) for col in df.columns.tolist()]
    if df.empty:
        return (
            DocumentInventoryItem(
                filename=filename,
                file_type="csv",
                status="empty",
                size_bytes=len(data),
                rows=0,
                columns=columns,
                error="CSV file contains headers but no data rows.",
            ),
            [],
        )

    chunks: list[DocumentChunk] = []
    header_line = f"Columns: {', '.join(columns)}"
    current_lines: list[str] = []
    group_start_row = 1
    chunk_counter = 0

    def _flush(end_row: int) -> None:
        nonlocal chunk_counter, current_lines
        if not current_lines:
            return
        chunk_counter += 1
        body = "\n".join([header_line, *current_lines])
        chunks.append(
            DocumentChunk(
                chunk_id=f"{filename}::r{group_start_row}-{end_row}::c{chunk_counter}",
                source=filename,
                file_type="csv",
                text=body,
                chunk_index=chunk_counter,
                row_start=group_start_row,
                row_end=end_row,
                metadata={
                    "row_start": group_start_row,
                    "row_end": end_row,
                    "columns": columns,
                },
            )
        )
        current_lines = []

    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        pairs = [f"{col}={row[col]}" for col in df.columns if pd.notna(row[col])]
        row_text = f"Row {idx}: " + " | ".join(pairs)

        projected_len = len(header_line) + sum(len(line) + 1 for line in current_lines) + len(row_text)
        if current_lines and (len(current_lines) >= rows_per_chunk or projected_len > chunk_size):
            _flush(idx - 1)
            group_start_row = idx

        current_lines.append(row_text)

    _flush(len(df))

    summary = f"{len(df)} rows, {len(columns)} columns ({', '.join(columns[:6])})"
    return (
        DocumentInventoryItem(
            filename=filename,
            file_type="csv",
            status="processed",
            size_bytes=len(data),
            rows=len(df),
            columns=columns,
            chunk_count=len(chunks),
            summary=summary,
        ),
        chunks,
    )


def process_uploaded_files(
    files: Iterable[tuple[str, bytes]],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    csv_rows_per_chunk: int = 20,
) -> IngestionResult:
    """Process an iterable of (filename, raw_bytes) pairs into inventory and chunks."""
    result = IngestionResult()

    for filename, data in files:
        ext = Path(filename).suffix.lower()
        file_type = ext.lstrip(".") or "unknown"

        if ext not in SUPPORTED_EXTENSIONS:
            result.inventory.append(
                DocumentInventoryItem(
                    filename=filename,
                    file_type=file_type,
                    status="unsupported",
                    size_bytes=len(data),
                    error=f"Unsupported file type '{ext or 'none'}'. Only PDF and CSV are supported.",
                )
            )
            continue

        if not data:
            result.inventory.append(
                DocumentInventoryItem(
                    filename=filename,
                    file_type=file_type,
                    status="empty",
                    size_bytes=0,
                    error="Uploaded file is empty (0 bytes).",
                )
            )
            continue

        if ext == ".pdf":
            item, doc_chunks = _extract_pdf(filename, data, chunk_size, chunk_overlap)
        else:
            item, doc_chunks = _extract_csv(filename, data, chunk_size, csv_rows_per_chunk)

        result.inventory.append(item)
        result.chunks.extend(doc_chunks)

    return result


def process_streamlit_uploads(
    uploaded_files: Iterable[object],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    csv_rows_per_chunk: int = 20,
) -> IngestionResult:
    """Adapter for Streamlit UploadedFile objects."""
    pairs = [(f.name, f.getvalue()) for f in uploaded_files]
    return process_uploaded_files(
        pairs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        csv_rows_per_chunk=csv_rows_per_chunk,
    )
