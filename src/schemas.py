"""Core data schemas for ForgeAI stages."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentChunk:
    """A traceable text chunk extracted from an uploaded document."""

    chunk_id: str
    source: str
    file_type: str
    text: str
    chunk_index: int
    page: int | None = None
    row_start: int | None = None
    row_end: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def citation_label(self) -> str:
        """Return a human-readable source citation for this chunk."""
        if self.page is not None:
            return f"{self.source} (p. {self.page})"
        if self.row_start is not None and self.row_end is not None:
            return f"{self.source} (rows {self.row_start}-{self.row_end})"
        return self.source


@dataclass
class DocumentInventoryItem:
    """Extraction status and metadata summary for one uploaded file."""

    filename: str
    file_type: str
    status: str  # "processed" | "empty" | "unreadable" | "unsupported"
    size_bytes: int
    pages: int | None = None
    rows: int | None = None
    columns: list[str] = field(default_factory=list)
    chunk_count: int = 0
    summary: str = ""
    error: str | None = None


@dataclass
class IngestionResult:
    """Combined output of document ingestion across all uploaded files."""

    inventory: list[DocumentInventoryItem] = field(default_factory=list)
    chunks: list[DocumentChunk] = field(default_factory=list)
