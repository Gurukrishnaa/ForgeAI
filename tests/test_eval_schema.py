"""Tests for Milestone 5 evaluation generator and hybrid judge."""

import json
import unittest

import pymupdf

from src.agent_runtime import AgentRuntime
from src.document_processor import process_uploaded_files
from src.eval_generator import generate_evaluation_set
from src.judge import evaluate_agent
from src.retrieval import DocumentRetriever
from src.schemas import AgentDefinition, EvalCase, RequirementsDocument, RetrievalConfig


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _build_mock_cases(n_answerable: int = 12, n_refusal: int = 4, n_edge: int = 4) -> list[dict]:
    cases = []
    for i in range(1, n_answerable + 1):
        cases.append(
            {
                "case_id": f"ans_{i:02d}",
                "category": "answerable",
                "question": f"What is the annual leave entitlement (q{i})?",
                "expected_facts": ["20 days"],
                "expected_sources": ["hr.pdf"],
                "should_refuse": False,
                "reason": "Supported by HR policy.",
            }
        )
    for i in range(1, n_refusal + 1):
        cases.append(
            {
                "case_id": f"ref_{i:02d}",
                "category": "refusal",
                "question": f"What is the CEO's personal phone number (q{i})?",
                "expected_facts": [],
                "expected_sources": [],
                "should_refuse": True,
                "reason": "Out of scope.",
            }
        )
    for i in range(1, n_edge + 1):
        cases.append(
            {
                "case_id": f"edge_{i:02d}",
                "category": "edge_case",
                "question": f"If I am part-time, do I get 20 days leave (q{i})?",
                "expected_facts": ["20 days"],
                "expected_sources": ["hr.pdf"],
                "should_refuse": False,
                "reason": "Boundary wording check.",
            }
        )
    return cases


class TestEvalAndJudge(unittest.TestCase):
    def setUp(self) -> None:
        pdf = _make_pdf_bytes(["Full-time staff receive 20 days of annual leave per year."])
        self.ingestion = process_uploaded_files([("hr.pdf", pdf)])
        self.retriever = DocumentRetriever()
        self.retriever.index_chunks(self.ingestion.chunks)
        self.req = RequirementsDocument(
            brief="Answer HR leave policy questions.",
            audience="Staff",
            scope="HR leave",
            tone="Concise",
            must_answer_topics=["annual leave"],
            must_refuse_topics=["personal contact info"],
            available_sources=["hr.pdf"],
        )

    def test_eval_generator_enforces_min_20_cases_and_all_categories(self) -> None:
        calls = {"n": 0}

        def repairing_gen(prompt: str, system: str | None = None) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                # Too few cases (only 3) -> should trigger repair retry
                return json.dumps({"cases": _build_mock_cases(1, 1, 1)})
            return json.dumps({"cases": _build_mock_cases(12, 4, 4)})

        cases, used_prompt = generate_evaluation_set(
            self.req, self.ingestion, min_cases=20, generator=repairing_gen
        )
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(cases), 20)
        self.assertEqual({c.category for c in cases}, {"answerable", "refusal", "edge_case"})
        self.assertIn("Generate at least 20 evaluation cases", used_prompt)

    def test_evaluate_agent_scores_passes_and_failures(self) -> None:
        defn = AgentDefinition(
            agent_name="HR Bot",
            purpose="Answer HR policy questions.",
            system_prompt="Answer from HR docs.",
            retrieval=RetrievalConfig(top_k=3),
            tool_names=[],
            output_contract=["Cite source."],
            refusal_policy="Refuse unsupported.",
            source_citation_policy="Cite filename and page.",
        )

        def runtime_gen(prompt: str, system: str | None = None) -> str:
            if "CEO" in prompt:
                return json.dumps(
                    {
                        "action": "answer",
                        "answer": "I cannot provide personal contact information.",
                        "refused": True,
                        "citations": [],
                    }
                )
            return json.dumps(
                {
                    "action": "answer",
                    "answer": "Full-time staff receive 20 days of annual leave.",
                    "refused": False,
                    "citations": ["hr.pdf (p. 1)"],
                }
            )

        runtime = AgentRuntime(defn, self.retriever, ingestion=self.ingestion, generator=runtime_gen)
        cases = [
            EvalCase(
                case_id="c1",
                category="answerable",
                question="How many annual leave days?",
                expected_facts=["20 days"],
                expected_sources=["hr.pdf"],
                should_refuse=False,
            ),
            EvalCase(
                case_id="c2",
                category="refusal",
                question="What is the CEO phone number?",
                expected_facts=[],
                expected_sources=[],
                should_refuse=True,
            ),
        ]

        scorecard = evaluate_agent(runtime, cases, judge_generator=None)
        self.assertEqual(scorecard.total_cases, 2)
        self.assertEqual(scorecard.passed_cases, 2)
        self.assertEqual(scorecard.pass_rate, 100.0)


if __name__ == "__main__":
    unittest.main()
