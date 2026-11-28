"""Targeted critic-optimizer loop with a strict 3-iteration maximum."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.agent_runtime import AgentRuntime
from src.failure_classifier import summarize_failures
from src.judge import evaluate_agent
from src.llm import TextGenerator, generate_validated_json, make_gemini_generator
from src.retrieval import DocumentRetriever
from src.schemas import (
    AgentDefinition,
    EvalCase,
    EvalScorecard,
    IngestionResult,
    IterationLog,
)

MAX_OPTIMIZER_ITERATIONS = 3
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def _apply_patch(definition: AgentDefinition, patch: dict[str, Any], iteration: int) -> AgentDefinition:
    updated = deepcopy(definition)
    if "system_prompt" in patch and isinstance(patch["system_prompt"], str) and patch["system_prompt"].strip():
        updated.system_prompt = patch["system_prompt"].strip()
    if "refusal_policy" in patch and isinstance(patch["refusal_policy"], str) and patch["refusal_policy"].strip():
        updated.refusal_policy = patch["refusal_policy"].strip()
    if (
        "source_citation_policy" in patch
        and isinstance(patch["source_citation_policy"], str)
        and patch["source_citation_policy"].strip()
    ):
        updated.source_citation_policy = patch["source_citation_policy"].strip()
    if "retrieval_top_k" in patch:
        top_k = int(patch["retrieval_top_k"])
        if 1 <= top_k <= 12:
            updated.retrieval.top_k = top_k
    if "output_contract" in patch and isinstance(patch["output_contract"], list):
        cleaned = [str(x).strip() for x in patch["output_contract"] if str(x).strip()]
        if cleaned:
            updated.output_contract = cleaned

    updated.version = f"1.{iteration}"
    return updated


def run_optimization_iteration(
    definition: AgentDefinition,
    current_scorecard: EvalScorecard,
    cases: list[EvalCase],
    retriever: DocumentRetriever,
    ingestion: IngestionResult,
    iteration: int,
    optimizer_generator: TextGenerator | None = None,
    runtime_generator: TextGenerator | None = None,
    judge_generator: TextGenerator | None = None,
) -> tuple[AgentDefinition, EvalScorecard, IterationLog]:
    """Run one targeted optimization iteration and re-evaluate on the saved eval set."""
    if iteration < 1 or iteration > MAX_OPTIMIZER_ITERATIONS:
        raise ValueError(
            f"Iteration {iteration} is out of bounds (1..{MAX_OPTIMIZER_ITERATIONS})."
        )

    failing_before = [r for r in current_scorecard.results if not r.passed]
    if not failing_before:
        log = IterationLog(
            iteration=iteration,
            failing_case_ids=[],
            failure_counts={},
            targeted_change="No change needed.",
            reason="All evaluation cases already passed.",
            expected_to_improve=[],
            score_before=current_scorecard.pass_rate,
            score_after=current_scorecard.pass_rate,
            regressions=[],
            decision="stop_all_passed",
        )
        return definition, current_scorecard, log

    opt_gen = optimizer_generator or make_gemini_generator()
    system_prompt = _load_prompt("optimizer.md")
    failure_summary = summarize_failures(current_scorecard)

    prompt = (
        f"Iteration: {iteration} of {MAX_OPTIMIZER_ITERATIONS}\n"
        f"Current Pass Rate: {current_scorecard.pass_rate}% "
        f"({current_scorecard.passed_cases}/{current_scorecard.total_cases})\n\n"
        f"Current Agent Definition:\n{json.dumps(definition.to_dict(), indent=2)}\n\n"
        f"Failing Cases:\n{failure_summary}"
    )

    def _validate_proposal(payload: dict[str, Any]) -> dict[str, Any]:
        change = str(payload.get("targeted_change", "")).strip()
        reason = str(payload.get("reason", "")).strip()
        patch = payload.get("patch")
        if not change or not reason or not isinstance(patch, dict) or not patch:
            raise ValueError("Proposal must include non-empty 'targeted_change', 'reason', and 'patch'.")
        expected = payload.get("expected_to_improve", [])
        if not isinstance(expected, list) or not all(isinstance(x, str) for x in expected):
            raise ValueError("'expected_to_improve' must be a list of strings.")
        return {
            "targeted_change": change,
            "reason": reason,
            "expected_to_improve": [x.strip() for x in expected if x.strip()],
            "patch": patch,
        }

    proposal = generate_validated_json(
        prompt=prompt,
        validator=_validate_proposal,
        generator=opt_gen,
        system_instruction=system_prompt,
    )

    updated_definition = _apply_patch(definition, proposal["patch"], iteration=iteration)

    rt_gen = runtime_generator or opt_gen
    runtime = AgentRuntime(
        definition=updated_definition,
        retriever=retriever,
        ingestion=ingestion,
        generator=rt_gen,
    )
    new_scorecard = evaluate_agent(runtime, cases, judge_generator=judge_generator)

    passed_before = {r.case_id for r in current_scorecard.results if r.passed}
    passed_after = {r.case_id for r in new_scorecard.results if r.passed}
    regressions = sorted(passed_before - passed_after)

    if new_scorecard.passed_cases == new_scorecard.total_cases:
        decision = "stop_all_passed"
    elif iteration >= MAX_OPTIMIZER_ITERATIONS:
        decision = "stop_max_iterations"
    elif new_scorecard.pass_rate <= current_scorecard.pass_rate:
        decision = "stop_no_improvement"
    else:
        decision = "continue"

    log = IterationLog(
        iteration=iteration,
        failing_case_ids=[r.case_id for r in failing_before],
        failure_counts=dict(current_scorecard.failure_counts),
        targeted_change=proposal["targeted_change"],
        reason=proposal["reason"],
        expected_to_improve=proposal["expected_to_improve"],
        score_before=current_scorecard.pass_rate,
        score_after=new_scorecard.pass_rate,
        regressions=regressions,
        decision=decision,
    )
    return updated_definition, new_scorecard, log


def optimize_agent(
    definition: AgentDefinition,
    initial_scorecard: EvalScorecard,
    cases: list[EvalCase],
    retriever: DocumentRetriever,
    ingestion: IngestionResult,
    max_iterations: int = MAX_OPTIMIZER_ITERATIONS,
    optimizer_generator: TextGenerator | None = None,
    runtime_generator: TextGenerator | None = None,
    judge_generator: TextGenerator | None = None,
) -> tuple[AgentDefinition, EvalScorecard, list[IterationLog]]:
    """Run up to `max_iterations` (capped at 3) optimization iterations."""
    capped = min(max_iterations, MAX_OPTIMIZER_ITERATIONS)
    current_def = definition
    current_scorecard = initial_scorecard
    logs: list[IterationLog] = []

    for it in range(1, capped + 1):
        if current_scorecard.passed_cases == current_scorecard.total_cases:
            break
        current_def, current_scorecard, log = run_optimization_iteration(
            definition=current_def,
            current_scorecard=current_scorecard,
            cases=cases,
            retriever=retriever,
            ingestion=ingestion,
            iteration=it,
            optimizer_generator=optimizer_generator,
            runtime_generator=runtime_generator,
            judge_generator=judge_generator,
        )
        logs.append(log)
        if log.decision != "continue":
            break

    return current_def, current_scorecard, logs
