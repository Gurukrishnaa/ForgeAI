"""Tests for Milestone 6 failure classifier, optimizer iteration limits, and honest reporting."""

import io
import json
import unittest
import zipfile

import pymupdf

from src.agent_runtime import AgentRuntime
from src.document_processor import process_uploaded_files
from src.judge import evaluate_agent
from src.optimizer import MAX_OPTIMIZER_ITERATIONS, optimize_agent, run_optimization_iteration
from src.report import build_artifacts_zip, generate_honest_report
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


class TestOptimizerAndReporting(unittest.TestCase):
    def setUp(self) -> None:
        pdf = _make_pdf_bytes(["Annual leave is 20 days per year. Sick leave is 10 days."])
        self.ingestion = process_uploaded_files([("hr.pdf", pdf)])
        self.retriever = DocumentRetriever()
        self.retriever.index_chunks(self.ingestion.chunks)
        self.req = RequirementsDocument(
            brief="Answer HR leave questions.",
            audience="Staff",
            scope="HR leave",
            tone="Concise",
            must_answer_topics=["annual leave", "dental insurance"],
            unsupported_requests=["dental insurance"],
            available_sources=["hr.pdf"],
        )
        self.defn = AgentDefinition(
            agent_name="HR Bot",
            purpose="Answer HR questions.",
            system_prompt="BAD_PROMPT_REFUSE_EVERYTHING",
            retrieval=RetrievalConfig(top_k=3),
            tool_names=[],
            output_contract=["Cite source."],
            refusal_policy="Refuse unsupported.",
            source_citation_policy="Cite page.",
        )
        self.cases = [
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
                question="Do we have dental insurance?",
                expected_facts=[],
                expected_sources=[],
                should_refuse=True,
            ),
        ]

    def test_optimizer_enforces_max_three_iterations(self) -> None:
        initial_scorecard = evaluate_agent(
            AgentRuntime(
                self.defn,
                self.retriever,
                self.ingestion,
                generator=lambda p, s=None: json.dumps(
                    {"action": "answer", "answer": "Cannot answer.", "refused": True, "citations": []}
                ),
            ),
            self.cases,
        )
        with self.assertRaises(ValueError):
            run_optimization_iteration(
                definition=self.defn,
                current_scorecard=initial_scorecard,
                cases=self.cases,
                retriever=self.retriever,
                ingestion=self.ingestion,
                iteration=MAX_OPTIMIZER_ITERATIONS + 1,
            )

    def test_optimizer_fixes_deliberate_failure_and_logs_before_after_score(self) -> None:
        def runtime_gen(prompt: str, system: str | None = None) -> str:
            if system and "BAD_PROMPT_REFUSE_EVERYTHING" in system:
                # Deliberate wrong refusal on answerable case
                return json.dumps(
                    {"action": "answer", "answer": "I must refuse.", "refused": True, "citations": []}
                )
            if "dental" in prompt.lower():
                return json.dumps(
                    {"action": "answer", "answer": "Not covered in documents.", "refused": True, "citations": []}
                )
            return json.dumps(
                {
                    "action": "answer",
                    "answer": "Annual leave is 20 days per year.",
                    "refused": False,
                    "citations": ["hr.pdf (p. 1)"],
                }
            )

        def opt_gen(prompt: str, system: str | None = None) -> str:
            return json.dumps(
                {
                    "targeted_change": "Update system_prompt to answer supported HR leave questions.",
                    "reason": "Fixed wrong_refusal on c1.",
                    "expected_to_improve": ["c1"],
                    "patch": {
                        "system_prompt": "Answer leave questions using retrieved HR evidence."
                    },
                }
            )

        initial_scorecard = evaluate_agent(
            AgentRuntime(self.defn, self.retriever, self.ingestion, generator=runtime_gen),
            self.cases,
        )
        self.assertEqual(initial_scorecard.pass_rate, 50.0)

        final_def, final_scorecard, logs = optimize_agent(
            definition=self.defn,
            initial_scorecard=initial_scorecard,
            cases=self.cases,
            retriever=self.retriever,
            ingestion=self.ingestion,
            optimizer_generator=opt_gen,
            runtime_generator=runtime_gen,
        )

        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0].score_before, 50.0)
        self.assertEqual(logs[0].score_after, 100.0)
        self.assertEqual(logs[0].regressions, [])
        self.assertEqual(final_def.version, "1.1")
        self.assertEqual(final_scorecard.pass_rate, 100.0)

    def test_honest_report_and_zip_bundle_with_remaining_failures(self) -> None:
        # Both cases fail -> report must NOT claim 100% and must list remaining failures
        failing_runtime = AgentRuntime(
            self.defn,
            self.retriever,
            self.ingestion,
            generator=lambda p, s=None: json.dumps(
                {"action": "answer", "answer": "Wrong ungrounded answer.", "refused": False, "citations": []}
            ),
        )
        scorecard = evaluate_agent(failing_runtime, self.cases)
        report = generate_honest_report(
            requirements=self.req,
            ingestion=self.ingestion,
            initial_scorecard=scorecard,
            final_definition=self.defn,
            final_scorecard=scorecard,
            iteration_logs=[],
        )

        self.assertIn("0.0%", report)
        self.assertNotIn("100.0%", report)
        self.assertIn("c1", report)
        self.assertIn("dental insurance", report)

        zip_bytes = build_artifacts_zip(
            requirements=self.req,
            final_definition=self.defn,
            eval_cases=self.cases,
            final_scorecard=scorecard,
            iteration_logs=[],
            report_md=report,
        )
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            self.assertEqual(
                names,
                {
                    "requirements.json",
                    "agent_definition.json",
                    "eval_cases.json",
                    "scorecard.json",
                    "iteration_logs.json",
                    "report.md",
                },
            )


if __name__ == "__main__":
    unittest.main()
