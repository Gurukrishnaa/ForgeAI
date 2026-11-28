"""Intake interviewer and structured requirements builder."""

from pathlib import Path
from typing import Any

from src.llm import TextGenerator, generate_validated_json, make_gemini_generator
from src.schemas import IngestionResult, IntakePlan, RequirementsDocument

MAX_INTAKE_QUESTIONS = 5
ALLOWED_TOOLS = ("csv_lookup", "calculator", "public_api", "current_date")
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def build_document_context(ingestion: IngestionResult, max_chunks_per_doc: int = 3) -> str:
    """Summarize processed documents and sample chunks for intake/requirements prompts."""
    lines: list[str] = ["Document Inventory:"]
    processed_sources: set[str] = set()

    for item in ingestion.inventory:
        if item.status == "processed":
            processed_sources.add(item.filename)
            extent = f"{item.pages} pages" if item.pages is not None else f"{item.rows} rows"
            cols = f", columns={item.columns}" if item.columns else ""
            lines.append(f"- {item.filename} ({item.file_type}, {extent}, {item.chunk_count} chunks{cols})")
        else:
            lines.append(f"- {item.filename} ({item.file_type}, status={item.status}: {item.error or ''})")

    if ingestion.chunks:
        lines.append("\nSample Excerpts:")
        counts: dict[str, int] = {}
        for chunk in ingestion.chunks:
            if chunk.source not in processed_sources:
                continue
            seen = counts.get(chunk.source, 0)
            if seen >= max_chunks_per_doc:
                continue
            counts[chunk.source] = seen + 1
            lines.append(f"[{chunk.citation_label()}] {chunk.text[:350]}")

    return "\n".join(lines)


def _validate_intake_payload(payload: dict[str, Any]) -> IntakePlan:
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list) or not all(isinstance(q, str) for q in raw_questions):
        raise ValueError("'questions' must be a list of strings.")

    cleaned = [q.strip() for q in raw_questions if q.strip()][:MAX_INTAKE_QUESTIONS]
    rationale = str(payload.get("rationale", "")).strip()
    return IntakePlan(questions=cleaned, rationale=rationale)


def generate_intake_questions(
    brief: str,
    ingestion: IngestionResult,
    generator: TextGenerator | None = None,
) -> IntakePlan:
    """Inspect the brief and documents and generate 0-5 clarifying questions."""
    if not brief.strip():
        raise ValueError("Agent brief cannot be empty.")

    gen = generator or make_gemini_generator()
    system_prompt = _load_prompt("intake.md")
    doc_context = build_document_context(ingestion)
    prompt = f"User Brief:\n{brief.strip()}\n\n{doc_context}"

    return generate_validated_json(
        prompt=prompt,
        validator=_validate_intake_payload,
        generator=gen,
        system_instruction=system_prompt,
    )


def _ensure_str_list(payload: dict[str, Any], key: str) -> list[str]:
    val = payload.get(key)
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"'{key}' must be a list of strings.")
    return [x.strip() for x in val if x.strip()]


def build_requirements_document(
    brief: str,
    ingestion: IngestionResult,
    questions: list[str],
    answers: dict[str, str],
    generator: TextGenerator | None = None,
) -> RequirementsDocument:
    """Produce a validated RequirementsDocument from brief, docs, and intake answers."""
    if not brief.strip():
        raise ValueError("Agent brief cannot be empty.")

    clarifications: dict[str, str] = {}
    open_questions: list[str] = []
    for q in questions[:MAX_INTAKE_QUESTIONS]:
        ans = (answers.get(q) or "").strip()
        if ans:
            clarifications[q] = ans
        else:
            open_questions.append(q)

    processed_sources = [item.filename for item in ingestion.inventory if item.status == "processed"]

    def _validate_requirements(payload: dict[str, Any]) -> RequirementsDocument:
        for req_str in ("audience", "scope", "tone"):
            val = payload.get(req_str)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"'{req_str}' must be a non-empty string.")

        must_answer = _ensure_str_list(payload, "must_answer_topics")
        must_refuse = _ensure_str_list(payload, "must_refuse_topics")
        output_reqs = _ensure_str_list(payload, "output_requirements")
        required_tools = _ensure_str_list(payload, "required_tools")

        invalid_tools = [t for t in required_tools if t not in ALLOWED_TOOLS]
        if invalid_tools:
            raise ValueError(
                f"Invalid tool(s) in 'required_tools': {invalid_tools}. Allowed: {list(ALLOWED_TOOLS)}"
            )

        sources_raw = payload.get("available_sources")
        if not isinstance(sources_raw, list) or not all(isinstance(x, str) for x in sources_raw):
            raise ValueError("'available_sources' must be a list of strings.")

        return RequirementsDocument(
            brief=brief.strip(),
            audience=payload["audience"].strip(),
            scope=payload["scope"].strip(),
            tone=payload["tone"].strip(),
            must_answer_topics=must_answer,
            must_refuse_topics=must_refuse,
            unsupported_requests=[],
            available_sources=processed_sources or [s.strip() for s in sources_raw if s.strip()],
            required_tools=required_tools,
            output_requirements=output_reqs,
            clarifications=clarifications,
            open_questions=open_questions,
        )

    gen = generator or make_gemini_generator()
    system_prompt = _load_prompt("requirements.md")
    doc_context = build_document_context(ingestion)

    qa_lines = ["Clarifications:"]
    if clarifications:
        for q, a in clarifications.items():
            qa_lines.append(f"- Q: {q}\n  A: {a}")
    else:
        qa_lines.append("- None provided")

    if open_questions:
        qa_lines.append("Unanswered Questions:")
        for q in open_questions:
            qa_lines.append(f"- {q}")

    prompt = f"User Brief:\n{brief.strip()}\n\n{doc_context}\n\n" + "\n".join(qa_lines)

    return generate_validated_json(
        prompt=prompt,
        validator=_validate_requirements,
        generator=gen,
        system_instruction=system_prompt,
    )
