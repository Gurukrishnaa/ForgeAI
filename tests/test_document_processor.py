"""Tests for Milestone 2 document ingestion and traceable retrieval."""

import unittest

import pymupdf

from src.document_processor import chunk_text, process_uploaded_files
from src.retrieval import DocumentRetriever


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory PDF containing the given page texts."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


class TestDocumentProcessor(unittest.TestCase):
    def test_multiple_pdfs_and_csv_produce_traceable_chunks(self) -> None:
        pdf_a = _make_pdf_bytes(
            [
                "Annual leave entitlement is 20 days per calendar year for full-time staff.",
                "Sick leave requires a medical certificate after 3 consecutive days.",
            ]
        )
        pdf_b = _make_pdf_bytes(
            [
                "Remote work is permitted up to 2 days per week with manager approval.",
            ]
        )
        csv_data = (
            b"part_id,part_name,lead_time_days,unit_price\n"
            b"SP-101,Fuel Injector Valve,14,420.50\n"
            b"SP-102,Cooling Pump Gasket,7,35.00\n"
        )

        result = process_uploaded_files(
            [
                ("hr_leave.pdf", pdf_a),
                ("remote_policy.pdf", pdf_b),
                ("spares.csv", csv_data),
            ]
        )

        self.assertEqual(len(result.inventory), 3)
        self.assertTrue(all(item.status == "processed" for item in result.inventory))
        self.assertGreaterEqual(len(result.chunks), 4)

        pdf_a_chunks = [c for c in result.chunks if c.source == "hr_leave.pdf"]
        self.assertEqual([c.page for c in pdf_a_chunks], [1, 2])
        self.assertEqual(pdf_a_chunks[0].citation_label(), "hr_leave.pdf (p. 1)")
        self.assertEqual(pdf_a_chunks[1].citation_label(), "hr_leave.pdf (p. 2)")

        csv_chunks = [c for c in result.chunks if c.source == "spares.csv"]
        self.assertEqual(len(csv_chunks), 1)
        self.assertEqual(csv_chunks[0].row_start, 1)
        self.assertEqual(csv_chunks[0].row_end, 2)
        self.assertEqual(csv_chunks[0].citation_label(), "spares.csv (rows 1-2)")
        self.assertIn("SP-101", csv_chunks[0].text)

    def test_empty_unreadable_and_unsupported_files(self) -> None:
        blank_pdf = _make_pdf_bytes([""])
        headers_only_csv = b"col_a,col_b\n"
        corrupt_pdf = b"%PDF-1.4 this is not valid pdf content"
        corrupt_csv = b"\xff\xfe\x00\x00"
        unsupported_txt = b"plain text notes"

        result = process_uploaded_files(
            [
                ("zero.pdf", b""),
                ("blank.pdf", blank_pdf),
                ("headers_only.csv", headers_only_csv),
                ("corrupt.pdf", corrupt_pdf),
                ("corrupt.csv", corrupt_csv),
                ("notes.txt", unsupported_txt),
            ]
        )

        statuses = {item.filename: item.status for item in result.inventory}
        self.assertEqual(statuses["zero.pdf"], "empty")
        self.assertEqual(statuses["blank.pdf"], "empty")
        self.assertEqual(statuses["headers_only.csv"], "empty")
        self.assertEqual(statuses["corrupt.pdf"], "unreadable")
        self.assertEqual(statuses["corrupt.csv"], "unreadable")
        self.assertEqual(statuses["notes.txt"], "unsupported")
        self.assertEqual(result.chunks, [])

    def test_chunk_text_respects_size_and_overlap(self) -> None:
        text = " ".join(f"word{i}" for i in range(200))
        chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c) <= 120 for c in chunks))
        for chunk in chunks:
            for token in chunk.split():
                self.assertTrue(token.startswith("word"), f"Mid-word split detected: {token!r}")

    def test_retriever_returns_traceable_source_hits(self) -> None:
        pdf = _make_pdf_bytes(
            [
                "Employees receive 20 days of annual leave.",
                "Travel expenses must be submitted within 14 days.",
            ]
        )
        csv_data = b"part_id,part_name,stock\nSP-900,Turbocharger Seal,12\n"
        ingestion = process_uploaded_files([("policy.pdf", pdf), ("catalogue.csv", csv_data)])

        retriever = DocumentRetriever()
        indexed = retriever.index_chunks(ingestion.chunks)
        self.assertEqual(indexed, len(ingestion.chunks))

        hits = retriever.query("annual leave days", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk.source, "policy.pdf")
        self.assertEqual(hits[0].chunk.page, 1)
        self.assertEqual(hits[0].citation, "policy.pdf (p. 1)")


if __name__ == "__main__":
    unittest.main()
