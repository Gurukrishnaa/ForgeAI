"""CSV lookup tool for searching structured rows from ingested CSV documents."""

from typing import Any

from src.schemas import IngestionResult


def run_csv_lookup(args: dict[str, Any], ingestion: IngestionResult | None = None, **_: Any) -> dict[str, Any]:
    """Search ingested CSV chunks for rows matching a query string or filename."""
    query = str(args.get("query", "")).strip().lower()
    filename = str(args.get("filename", "")).strip().lower()
    max_matches = int(args.get("limit", 10))

    if not query:
        return {"error": "Missing 'query' argument."}
    if ingestion is None:
        return {"matches": [], "note": "No ingested documents available."}

    matches: list[dict[str, str]] = []
    for chunk in ingestion.chunks:
        if chunk.file_type != "csv":
            continue
        if filename and filename not in chunk.source.lower():
            continue

        for line in chunk.text.splitlines():
            if not line.startswith("Row "):
                continue
            if query in line.lower():
                matches.append({"source": chunk.citation_label(), "row": line})
                if len(matches) >= max_matches:
                    return {"query": query, "matches": matches}

    return {"query": query, "matches": matches}
