"""Failure classification for failed evaluation cases."""

from src.schemas import EvalResult, EvalScorecard

FAILURE_CATEGORIES = (
    "retrieval_miss",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
)


def classify_failures(scorecard: EvalScorecard) -> dict[str, list[EvalResult]]:
    """Group failed evaluation results by failure category."""
    grouped: dict[str, list[EvalResult]] = {cat: [] for cat in FAILURE_CATEGORIES}
    for result in scorecard.results:
        if result.passed:
            continue
        category = result.failure_category or "prompt_defect"
        if category not in grouped:
            category = "prompt_defect"
        grouped[category].append(result)
    return grouped


def summarize_failures(scorecard: EvalScorecard) -> str:
    """Return a concise text summary of failing cases for the optimizer and reports."""
    failures = [r for r in scorecard.results if not r.passed]
    if not failures:
        return "All evaluation cases passed."

    lines: list[str] = []
    for r in failures:
        lines.append(
            f"- {r.case_id} [{r.category}] ({r.failure_category or 'prompt_defect'}): "
            f"Q={r.question} | Retrieved={r.retrieved_sources} | "
            f"Explanation={r.judge_explanation}"
        )
    return "\n".join(lines)
