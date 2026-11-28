"""Tests for Milestone 4 tool registry, agent generator, and generic AgentRuntime."""

import json
import unittest

import pymupdf

from src.agent_generator import generate_agent_definition
from src.agent_runtime import AgentRuntime
from src.document_processor import process_uploaded_files
from src.retrieval import DocumentRetriever
from src.schemas import AgentDefinition, RequirementsDocument, RetrievalConfig
from src.tools.registry import TOOL_REGISTRY, get_allowed_tools


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


class TestAgentRuntimeAndTools(unittest.TestCase):
    def setUp(self) -> None:
        pdf = _make_pdf_bytes(
            [
                "Annual leave entitlement is 20 days per calendar year for shore staff.",
            ]
        )
        csv_data = b"part_id,part_name,unit_price\nSP-101,Fuel Valve,250.00\n"
        self.ingestion = process_uploaded_files([("hr.pdf", pdf), ("spares.csv", csv_data)])
        self.retriever = DocumentRetriever()
        self.retriever.index_chunks(self.ingestion.chunks)

    def test_tool_registry_and_calculator_and_csv_lookup(self) -> None:
        calc_res = TOOL_REGISTRY["calculator"].handler({"expression": "250 * 3 + 15"})
        self.assertEqual(calc_res["result"], 765)

        csv_res = TOOL_REGISTRY["csv_lookup"].handler({"query": "SP-101"}, ingestion=self.ingestion)
        self.assertEqual(len(csv_res["matches"]), 1)
        self.assertIn("Fuel Valve", csv_res["matches"][0]["row"])

        date_res = TOOL_REGISTRY["current_date"].handler({})
        self.assertIn("utc_date", date_res)

        with self.assertRaises(ValueError):
            get_allowed_tools(["calculator", "nonexistent_tool"])

    def test_agent_definition_serialization_and_generator_tool_constraints(self) -> None:
        req = RequirementsDocument(
            brief="Answer HR leave policy questions for shore staff.",
            audience="Shore staff",
            scope="HR leave policy only",
            tone="Professional",
            must_answer_topics=["annual leave"],
            must_refuse_topics=["weather forecasts"],
            available_sources=["hr.pdf"],
            required_tools=[],
        )
        calls = {"n": 0}

        def fake_gen(prompt: str, system: str | None = None) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps(
                    {
                        "agent_name": "HR Assistant",
                        "purpose": "Answer HR policy questions.",
                        "system_prompt": "Answer strictly from HR documents.",
                        "retrieval": {"chunk_size": 800, "chunk_overlap": 150, "top_k": 4},
                        "tool_names": ["weather_magic_tool"],
                        "output_contract": ["Cite page number."],
                        "refusal_policy": "Refuse unsupported questions.",
                        "source_citation_policy": "Cite filename and page.",
                    }
                )
            return json.dumps(
                {
                    "agent_name": "HR Assistant",
                    "purpose": "Answer HR policy questions.",
                    "system_prompt": "Answer strictly from HR documents.",
                    "retrieval": {"chunk_size": 800, "chunk_overlap": 150, "top_k": 4},
                    "tool_names": [],
                    "output_contract": ["Cite page number."],
                    "refusal_policy": "Refuse unsupported questions.",
                    "source_citation_policy": "Cite filename and page.",
                }
            )

        defn = generate_agent_definition(req, self.ingestion, generator=fake_gen)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(defn.tool_names, [])
        self.assertNotIn("public_api", defn.tool_names)

        roundtrip = AgentDefinition.from_dict(defn.to_dict())
        self.assertEqual(roundtrip.agent_name, defn.agent_name)
        self.assertEqual(roundtrip.retrieval.top_k, 4)

    def test_runtime_answers_with_citations_and_runs_allowed_tool_only(self) -> None:
        defn = AgentDefinition(
            agent_name="Procurement Helper",
            purpose="Answer spares queries and compute order totals.",
            system_prompt="Use retrieved evidence and allowed tools only.",
            retrieval=RetrievalConfig(top_k=4),
            tool_names=["calculator"],
            output_contract=["Include citations."],
            refusal_policy="Refuse out-of-scope questions.",
            source_citation_policy="Cite source label.",
        )

        step = {"n": 0}

        def fake_runtime_gen(prompt: str, system: str | None = None) -> str:
            step["n"] += 1
            if step["n"] == 1:
                # First try an unauthorized tool to verify repair/enforcement blocks it
                return json.dumps({"action": "tool_call", "tool": "public_api", "args": {"url": "https://x.com"}})
            if step["n"] == 2:
                return json.dumps({"action": "tool_call", "tool": "calculator", "args": {"expression": "250 * 2"}})
            return json.dumps(
                {
                    "action": "answer",
                    "answer": "Two Fuel Valves (SP-101) cost 500.",
                    "refused": False,
                    "citations": ["spares.csv (rows 1-1)"],
                }
            )

        runtime = AgentRuntime(defn, self.retriever, ingestion=self.ingestion, generator=fake_runtime_gen)
        resp = runtime.ask("How much do 2 Fuel Valves cost?")

        self.assertFalse(resp.refused)
        self.assertIn("500", resp.answer)
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0]["tool"], "calculator")
        self.assertEqual(resp.tool_calls[0]["output"]["result"], 500)


if __name__ == "__main__":
    unittest.main()
