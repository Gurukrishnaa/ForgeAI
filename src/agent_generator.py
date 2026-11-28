"""Generate a declarative AgentDefinition from validated requirements."""

import json
from pathlib import Path
from typing import Any

from src.llm import TextGenerator, generate_validated_json, make_gemini_generator
from src.schemas import AgentDefinition, IngestionResult, RequirementsDocument, RetrievalConfig
from src.tools.registry import TOOL_REGISTRY

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def _validate_agent_definition(payload: dict[str, Any]) -> AgentDefinition:
    for field_name in ("agent_name", "purpose", "system_prompt", "refusal_policy", "source_citation_policy"):
        val = payload.get(field_name)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"'{field_name}' must be a non-empty string.")

    ret_raw = payload.get("retrieval")
    if not isinstance(ret_raw, dict):
        raise ValueError("'retrieval' must be a JSON object.")

    chunk_size = int(ret_raw.get("chunk_size", 800))
    chunk_overlap = int(ret_raw.get("chunk_overlap", 150))
    top_k = int(ret_raw.get("top_k", 5))
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size or top_k <= 0:
        raise ValueError("Invalid 'retrieval' parameters.")

    tool_names = payload.get("tool_names", [])
    if not isinstance(tool_names, list) or not all(isinstance(t, str) for t in tool_names):
        raise ValueError("'tool_names' must be a list of strings.")

    invalid_tools = [t for t in tool_names if t not in TOOL_REGISTRY]
    if invalid_tools:
        raise ValueError(
            f"Invalid tool(s) in 'tool_names': {invalid_tools}. Allowed: {sorted(TOOL_REGISTRY.keys())}"
        )

    output_contract = payload.get("output_contract", [])
    if not isinstance(output_contract, list) or not all(isinstance(c, str) for c in output_contract):
        raise ValueError("'output_contract' must be a list of strings.")

    return AgentDefinition(
        agent_name=payload["agent_name"].strip(),
        purpose=payload["purpose"].strip(),
        system_prompt=payload["system_prompt"].strip(),
        retrieval=RetrievalConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap, top_k=top_k),
        tool_names=list(dict.fromkeys(t.strip() for t in tool_names if t.strip())),
        output_contract=[c.strip() for c in output_contract if c.strip()],
        refusal_policy=payload["refusal_policy"].strip(),
        source_citation_policy=payload["source_citation_policy"].strip(),
        version=str(payload.get("version", "1.0")).strip() or "1.0",
    )


def generate_agent_definition(
    requirements: RequirementsDocument,
    ingestion: IngestionResult,
    generator: TextGenerator | None = None,
) -> AgentDefinition:
    """Generate and validate a declarative AgentDefinition from requirements."""
    gen = generator or make_gemini_generator()
    system_prompt = _load_prompt("agent_generation.md")

    tools_summary = "\n".join(
        f"- {spec.name}: {spec.description} (args: {spec.input_schema})"
        for spec in TOOL_REGISTRY.values()
    )
    doc_summary = "\n".join(
        f"- {item.filename} ({item.file_type}, status={item.status})"
        for item in ingestion.inventory
    )

    prompt = (
        f"Available Tool Registry:\n{tools_summary}\n\n"
        f"Uploaded Documents:\n{doc_summary}\n\n"
        f"Validated Requirements Document:\n{json.dumps(requirements.to_dict(), indent=2)}"
    )

    return generate_validated_json(
        prompt=prompt,
        validator=_validate_agent_definition,
        generator=gen,
        system_instruction=system_prompt,
    )
