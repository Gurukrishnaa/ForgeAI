"""Automatic evaluation suite generator grounded in uploaded documents."""

import json
from pathlib import Path
from typing import Any

from src.intake import build_document_context
from src.llm import TextGenerator, generate_validated_json, make_gemini_generator
from src.schemas import EvalCase, IngestionResult, RequirementsDocument

VALID_CATEGORIES = ("answerable", "refusal", "edge_case")
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def generate_evaluation_set(
    requirements: RequirementsDocument,
    ingestion: IngestionResult,
    min_cases: int = 20,
    generator: TextGenerator | None = None,
) -> tuple[list[EvalCase], str]:
    """Generate and validate at least `min_cases` evaluation cases plus the prompt used."""
    processed_sources = {item.filename for item in ingestion.inventory if item.status == "processed"}
    if not processed_sources:
        raise ValueError("Cannot generate evaluation cases without at least one processed document.")

    gen = generator or make_gemini_generator()
    system_prompt = _load_prompt("eval_generation.md")
    doc_context = build_document_context(ingestion, max_chunks_per_doc=6)

    user_prompt = (
        f"Generate at least {min_cases} evaluation cases.\n\n"
        f"Requirements Document:\n{json.dumps(requirements.to_dict(), indent=2)}\n\n"
        f"{doc_context}"
    )

    def _validate(payload: dict[str, Any]) -> list[EvalCase]:
        raw_cases = payload.get("cases")
        if not isinstance(raw_cases, list):
            raise ValueError("'cases' must be a list.")

        cases: list[EvalCase] = []
        categories_seen: set[str] = set()

        for idx, item in enumerate(raw_cases, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Case #{idx} must be a JSON object.")

            category = str(item.get("category", "")).strip()
            if category not in VALID_CATEGORIES:
                raise ValueError(f"Case #{idx} has invalid category '{category}'.")
            categories_seen.add(category)

            question = str(item.get("question", "")).strip()
            if not question:
                raise ValueError(f"Case #{idx} is missing 'question'.")

            should_refuse = bool(item.get("should_refuse", category == "refusal"))
            expected_facts = item.get("expected_facts", [])
            expected_sources = item.get("expected_sources", [])

            if not isinstance(expected_facts, list) or not all(isinstance(f, str) for f in expected_facts):
                raise ValueError(f"Case #{idx} 'expected_facts' must be a list of strings.")
            if not isinstance(expected_sources, list) or not all(isinstance(s, str) for s in expected_sources):
                raise ValueError(f"Case #{idx} 'expected_sources' must be a list of strings.")

            valid_sources = [s.strip() for s in expected_sources if s.strip() in processed_sources]
            if category == "answerable" and not valid_sources:
                raise ValueError(
                    f"Answerable case #{idx} must cite at least one processed source from {sorted(processed_sources)}."
                )

            cases.append(
                EvalCase(
                    case_id=str(item.get("case_id") or f"case_{idx:02d}").strip(),
                    category=category,
                    question=question,
                    expected_facts=[f.strip() for f in expected_facts if f.strip()],
                    expected_sources=valid_sources,
                    should_refuse=should_refuse,
                    reason=str(item.get("reason", "")).strip(),
                    notes=str(item.get("notes", "")).strip(),
                )
            )

        if len(cases) < min_cases:
            raise ValueError(f"Generated {len(cases)} cases, but at least {min_cases} are required.")

        missing_cats = [c for c in VALID_CATEGORIES if c not in categories_seen]
        if missing_cats:
            raise ValueError(f"Evaluation set is missing required categories: {missing_cats}")

        return cases

    cases = generate_validated_json(
        prompt=user_prompt,
        validator=_validate,
        generator=gen,
        system_instruction=system_prompt,
    )
    return cases, user_prompt
