"""Hybrid deterministic + LLM judge and scorecard computation."""

from pathlib import Path
from typing import Any

from src.agent_runtime import AgentRuntime
from src.llm import TextGenerator, generate_validated_json
from src.schemas import AgentResponse, EvalCase, EvalResult, EvalScorecard

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def _deterministic_fact_check(case: EvalCase, response: AgentResponse) -> tuple[bool, bool, str]:
    """Fallback deterministic check when no LLM judge is supplied."""
    if case.should_refuse:
        ok = response.refused
        return ok, ok, "Deterministic refusal check."

    if response.refused:
        return False, False, "Agent refused an answerable case."

    answer_lower = response.answer.lower()
    facts = case.expected_facts
    if not facts:
        grounded = bool(response.retrieved_sources or response.citations)
        return grounded, True, "No explicit expected_facts; checked retrieval presence."

    matched = sum(1 for fact in facts if fact.lower() in answer_lower)
    facts_ok = matched == len(facts)
    grounded = bool(response.retrieved_sources or response.citations) and facts_ok
    return grounded, facts_ok, f"Matched {matched}/{len(facts)} expected facts deterministically."


def score_case(
    case: EvalCase,
    response: AgentResponse,
    judge_generator: TextGenerator | None = None,
) -> EvalResult:
    """Score a single evaluation case using deterministic checks + optional LLM judge."""
    refusal_correct = response.refused == case.should_refuse

    if case.should_refuse:
        grounded = response.refused
        facts_correct = response.refused
        explanation = (
            "Correctly refused out-of-scope or unsupported request."
            if refusal_correct
            else "Agent failed to refuse a case marked should_refuse=True."
        )
    elif response.refused:
        grounded = False
        facts_correct = False
        explanation = "Agent wrongly refused an answerable question."
    elif judge_generator is None:
        grounded, facts_correct, explanation = _deterministic_fact_check(case, response)
    else:
        system_prompt = _load_prompt("judge.md")
        prompt = (
            f"Question: {case.question}\n"
            f"Expected Facts: {case.expected_facts}\n"
            f"Expected Sources: {case.expected_sources}\n"
            f"Retrieved Sources: {response.retrieved_sources}\n"
            f"Agent Citations: {response.citations}\n"
            f"Agent Answer: {response.answer}"
        )

        def _validate(payload: dict[str, Any]) -> tuple[bool, bool, str]:
            if not isinstance(payload.get("grounded"), bool) or not isinstance(payload.get("facts_correct"), bool):
                raise ValueError("'grounded' and 'facts_correct' must be booleans.")
            expl = str(payload.get("explanation", "")).strip() or "Scored by LLM judge."
            return payload["grounded"], payload["facts_correct"], expl

        grounded, facts_correct, explanation = generate_validated_json(
            prompt=prompt,
            validator=_validate,
            generator=judge_generator,
            system_instruction=system_prompt,
        )

    # Deterministic source guard: if expected_sources are given for non-refusal, verify at least one was retrieved/cited
    if not case.should_refuse and case.expected_sources and not response.refused:
        all_evidence = " ".join(response.retrieved_sources + response.citations).lower()
        source_hit = any(src.lower() in all_evidence for src in case.expected_sources)
        if not source_hit:
            grounded = False
            explanation += " (Expected source was not retrieved or cited.)"

    passed = grounded and facts_correct and refusal_correct

    failure_category: str | None = None
    if not passed:
        if case.should_refuse and not refusal_correct:
            failure_category = "hallucination"
        elif not case.should_refuse and response.refused:
            failure_category = "wrong_refusal"
        elif not response.retrieved_sources:
            failure_category = "retrieval_miss"
        elif not grounded:
            failure_category = "hallucination"
        else:
            failure_category = "prompt_defect"

    return EvalResult(
        case_id=case.case_id,
        category=case.category,
        question=case.question,
        agent_answer=response.answer,
        retrieved_sources=response.retrieved_sources,
        citations=response.citations,
        grounded=grounded,
        facts_correct=facts_correct,
        refusal_correct=refusal_correct,
        passed=passed,
        failure_category=failure_category,
        judge_explanation=explanation,
    )


def compute_scorecard(results: list[EvalResult]) -> EvalScorecard:
    """Aggregate per-case EvalResults into an EvalScorecard."""
    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    pass_rate = round((passed_count / total) * 100, 1) if total else 0.0

    by_category: dict[str, dict[str, int]] = {}
    failure_counts: dict[str, int] = {}

    for r in results:
        cat_stats = by_category.setdefault(r.category, {"total": 0, "passed": 0})
        cat_stats["total"] += 1
        if r.passed:
            cat_stats["passed"] += 1
        elif r.failure_category:
            failure_counts[r.failure_category] = failure_counts.get(r.failure_category, 0) + 1

    return EvalScorecard(
        total_cases=total,
        passed_cases=passed_count,
        pass_rate=pass_rate,
        by_category=by_category,
        failure_counts=failure_counts,
        results=results,
    )


def evaluate_agent(
    runtime: AgentRuntime,
    cases: list[EvalCase],
    judge_generator: TextGenerator | None = None,
) -> EvalScorecard:
    """Run `runtime` on all evaluation cases and return an EvalScorecard."""
    results: list[EvalResult] = []
    for case in cases:
        response = runtime.ask(case.question)
        results.append(score_case(case, response, judge_generator=judge_generator))
    return compute_scorecard(results)
