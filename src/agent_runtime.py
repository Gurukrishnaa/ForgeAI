"""Generic agent runtime shared by both evaluation and interactive chat."""

import json
from typing import Any

from src.llm import TextGenerator, generate_validated_json, make_gemini_generator
from src.retrieval import DocumentRetriever
from src.schemas import AgentDefinition, AgentResponse, IngestionResult
from src.tools.registry import get_allowed_tools


class AgentRuntime:
    """Executes any declarative AgentDefinition over retrieved evidence and allowed tools."""

    def __init__(
        self,
        definition: AgentDefinition,
        retriever: DocumentRetriever,
        ingestion: IngestionResult | None = None,
        generator: TextGenerator | None = None,
    ) -> None:
        self.definition = definition
        self.retriever = retriever
        self.ingestion = ingestion
        self._generator = generator
        self._allowed_tools = get_allowed_tools(definition.tool_names)

    def _get_generator(self) -> TextGenerator:
        if self._generator is None:
            self._generator = make_gemini_generator()
        return self._generator

    def _build_system_instruction(self) -> str:
        parts = [
            self.definition.system_prompt,
            f"Refusal Policy: {self.definition.refusal_policy}",
            f"Source Citation Policy: {self.definition.source_citation_policy}",
        ]
        if self.definition.output_contract:
            contract = "\n".join(f"- {rule}" for rule in self.definition.output_contract)
            parts.append(f"Output Contract:\n{contract}")

        if self._allowed_tools:
            tools_desc = "\n".join(
                f"- {spec.name}: {spec.description} (args: {spec.input_schema})"
                for spec in self._allowed_tools.values()
            )
            parts.append(f"Allowed Tools:\n{tools_desc}")
        else:
            parts.append("Allowed Tools: None. Do not request any tool calls.")

        parts.append(
            "Response Format:\n"
            "Return ONLY a JSON object. Either:\n"
            '1) {"action": "tool_call", "tool": "<allowed_tool_name>", "args": {...}}\n'
            '2) {"action": "answer", "answer": "...", "refused": false, "citations": ["source (p. 1)"]}\n'
            "Set `refused` to true if the question is out of scope or lacks supporting evidence."
        )
        return "\n\n".join(parts)

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        max_tool_steps: int = 2,
    ) -> AgentResponse:
        """Answer a user or evaluation question using retrieved chunks and allowed tools."""
        hits = self.retriever.query(question, top_k=self.definition.retrieval.top_k)
        retrieved_sources = list(dict.fromkeys(hit.citation for hit in hits))

        if hits:
            evidence_block = "\n".join(f"- [{hit.citation}] {hit.chunk.text}" for hit in hits)
        else:
            evidence_block = "No relevant document chunks were retrieved."

        history_lines: list[str] = []
        if history:
            for turn in history[-4:]:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                history_lines.append(f"{role}: {content}")

        tool_observations: list[str] = []
        tool_calls_log: list[dict[str, Any]] = []
        system_instruction = self._build_system_instruction()
        gen = self._get_generator()

        for step in range(max_tool_steps + 1):
            prompt_parts = [f"Retrieved Evidence:\n{evidence_block}"]
            if history_lines:
                prompt_parts.append("Recent Conversation:\n" + "\n".join(history_lines))
            if tool_observations:
                prompt_parts.append("Tool Results:\n" + "\n".join(tool_observations))
            prompt_parts.append(f"User Question: {question}")
            if step == max_tool_steps:
                prompt_parts.append("Tool limit reached. You MUST now return a final 'answer' JSON.")

            prompt = "\n\n".join(prompt_parts)

            def _validate_step(payload: dict[str, Any]) -> dict[str, Any]:
                action = str(payload.get("action", "answer")).strip()
                if action == "tool_call":
                    tool_name = str(payload.get("tool", "")).strip()
                    if tool_name not in self._allowed_tools:
                        raise ValueError(
                            f"Tool '{tool_name}' is not allowed. Allowed: {list(self._allowed_tools.keys())}"
                        )
                    args = payload.get("args", {})
                    if not isinstance(args, dict):
                        raise ValueError("'args' must be a JSON object.")
                    return {"action": "tool_call", "tool": tool_name, "args": args}

                answer = payload.get("answer")
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("'answer' must be a non-empty string.")
                refused = bool(payload.get("refused", False))
                citations = payload.get("citations", [])
                if not isinstance(citations, list) or not all(isinstance(c, str) for c in citations):
                    raise ValueError("'citations' must be a list of strings.")
                return {
                    "action": "answer",
                    "answer": answer.strip(),
                    "refused": refused,
                    "citations": [c.strip() for c in citations if c.strip()],
                }

            parsed = generate_validated_json(
                prompt=prompt,
                validator=_validate_step,
                generator=gen,
                system_instruction=system_instruction,
            )

            if parsed["action"] == "tool_call" and step < max_tool_steps:
                tool_name = parsed["tool"]
                args = parsed["args"]
                spec = self._allowed_tools[tool_name]
                output = spec.handler(args, ingestion=self.ingestion)
                tool_calls_log.append({"tool": tool_name, "args": args, "output": output})
                tool_observations.append(f"- {tool_name}({json.dumps(args)}) => {json.dumps(output)}")
                continue

            return AgentResponse(
                answer=parsed["answer"],
                refused=parsed["refused"],
                citations=parsed["citations"],
                retrieved_sources=retrieved_sources,
                tool_calls=tool_calls_log,
            )

        return AgentResponse(
            answer="Unable to complete response within tool step limits.",
            refused=True,
            citations=[],
            retrieved_sources=retrieved_sources,
            tool_calls=tool_calls_log,
        )
