"""Tests for Milestone 3 intake interviewer, requirements validation, and groundability guard."""

import json
import unittest

import pymupdf

from src.document_processor import process_uploaded_files
from src.groundability import assess_groundability
from src.intake import MAX_INTAKE_QUESTIONS, build_requirements_document, generate_intake_questions
from src.retrieval import DocumentRetriever


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


class TestIntakeAndGroundability(unittest.TestCase):
    def setUp(self) -> None:
        pdf = _make_pdf_bytes(
            [
                "Annual leave entitlement is 20 days per calendar year. Sick leave is 10 days.",
                "Remote work is allowed up to 2 days per week with manager approval.",
            ]
        )
        self.ingestion = process_uploaded_files([("hr_policy.pdf", pdf)])
        self.retriever = DocumentRetriever()
        self.retriever.index_chunks(self.ingestion.chunks)

    def test_intake_enforces_five_question_maximum(self) -> None:
        def fake_gen(prompt: str, system: str | None = None) -> str:
            return json.dumps(
                {
                    "questions": [f"Question {i}?" for i in range(1, 9)],
                    "rationale": "Clarifying scope.",
                }
            )

        plan = generate_intake_questions(
            "Build an HR assistant for shore staff.",
            self.ingestion,
            generator=fake_gen,
        )
        self.assertEqual(len(plan.questions), MAX_INTAKE_QUESTIONS)

    def test_requirements_repairs_invalid_tool_name_and_preserves_open_questions(self) -> None:
        calls = {"count": 0}

        def repairing_gen(prompt: str, system: str | None = None) -> str:
            calls["count"] += 1
            if calls["count"] == 1:
                return json.dumps(
                    {
                        "audience": "Shore HR staff",
                        "scope": "Answer HR leave and remote work policies.",
                        "tone": "Professional",
                        "must_answer_topics": ["annual leave", "stock options"],
                        "must_refuse_topics": ["personal salary negotiation"],
                        "available_sources": ["hr_policy.pdf"],
                        "required_tools": ["invented_weather_tool"],
                        "output_requirements": ["cite source page"],
                    }
                )
            return json.dumps(
                {
                    "audience": "Shore HR staff",
                    "scope": "Answer HR leave and remote work policies.",
                    "tone": "Professional",
                    "must_answer_topics": ["annual leave", "stock options"],
                    "must_refuse_topics": ["personal salary negotiation"],
                    "available_sources": ["hr_policy.pdf"],
                    "required_tools": [],
                    "output_requirements": ["cite source page"],
                }
            )

        questions = ["Who is the audience?", "Should ungrounded questions be refused?"]
        answers = {"Who is the audience?": "Shore HR staff"}

        req = build_requirements_document(
            "Build an HR assistant for shore staff.",
            self.ingestion,
            questions=questions,
            answers=answers,
            generator=repairing_gen,
        )

        self.assertEqual(calls["count"], 2)
        self.assertEqual(req.required_tools, [])
        self.assertEqual(req.clarifications, {"Who is the audience?": "Shore HR staff"})
        self.assertEqual(req.open_questions, ["Should ungrounded questions be refused?"])

    def test_groundability_flags_unsupported_topics(self) -> None:
        def req_gen(prompt: str, system: str | None = None) -> str:
            return json.dumps(
                {
                    "audience": "Shore staff",
                    "scope": "HR policy Q&A",
                    "tone": "Concise",
                    "must_answer_topics": [
                        "annual leave entitlement",
                        "cryptocurrency payroll disbursement",
                    ],
                    "must_refuse_topics": ["medical diagnoses"],
                    "available_sources": ["hr_policy.pdf"],
                    "required_tools": [],
                    "output_requirements": ["cite page number"],
                }
            )

        req = build_requirements_document(
            "Answer HR questions including annual leave and cryptocurrency payroll.",
            self.ingestion,
            questions=[],
            answers={},
            generator=req_gen,
        )
        assessed = assess_groundability(req, self.ingestion, self.retriever)

        statuses = {item.topic: item.status for item in assessed.groundability}
        self.assertEqual(statuses["annual leave entitlement"], "supported")
        self.assertEqual(statuses["cryptocurrency payroll disbursement"], "unsupported")
        self.assertIn("cryptocurrency payroll disbursement", assessed.unsupported_requests)


if __name__ == "__main__":
    unittest.main()
