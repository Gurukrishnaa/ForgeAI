"""Honest final report generator and downloadable ZIP artifact bundler."""

import io
import json
import zipfile

from src.schemas import (
    AgentDefinition,
    EvalCase,
    EvalScorecard,
    IngestionResult,
    IterationLog,
    RequirementsDocument,
)


def generate_honest_report(
    requirements: RequirementsDocument,
    ingestion: IngestionResult,
    initial_scorecard: EvalScorecard,
    final_definition: AgentDefinition,
    final_scorecard: EvalScorecard,
    iteration_logs: list[IterationLog],
) -> str:
    """Build an honest Markdown report summarizing quality, changes, and remaining failures."""
    lines: list[str] = [
        f"# ForgeAI Quality Report — {final_definition.agent_name}",
        "",
        "## 1. Brief & Document Summary",
        f"- **Brief:** {requirements.brief}",
        f"- **Audience:** {requirements.audience}",
        f"- **Scope:** {requirements.scope}",
        f"- **Processed Sources:** {', '.join(requirements.available_sources) or 'None'}",
        f"- **Total Indexed Chunks:** {len(ingestion.chunks)}",
        "",
        "## 2. Final Agent Definition",
        f"- **Name:** {final_definition.agent_name} (`v{final_definition.version}`)",
        f"- **Purpose:** {final_definition.purpose}",
        f"- **Tools:** {', '.join(final_definition.tool_names) or 'None'}",
        f"- **Retrieval:** `chunk_size={final_definition.retrieval.chunk_size}`, "
        f"`overlap={final_definition.retrieval.chunk_overlap}`, `top_k={final_definition.retrieval.top_k}`",
        "",
        "## 3. Evaluation Overview",
        f"- **Total Cases:** {final_scorecard.total_cases}",
        f"- **Initial Score:** {initial_scorecard.pass_rate}% "
        f"({initial_scorecard.passed_cases}/{initial_scorecard.total_cases})",
        f"- **Final Score:** {final_scorecard.pass_rate}% "
        f"({final_scorecard.passed_cases}/{final_scorecard.total_cases})",
        "",
        "### Category Breakdown (Final)",
    ]

    for cat, stats in sorted(final_scorecard.by_category.items()):
        lines.append(f"- **{cat}:** {stats['passed']}/{stats['total']} passed")

    lines.extend(["", "## 4. Optimization Iterations"])
    if not iteration_logs:
        lines.append("- No optimization iterations were run.")
    else:
        for log in iteration_logs:
            lines.append(
                f"- **Iteration {log.iteration}:** {log.score_before}% → {log.score_after}% "
                f"| **Change:** {log.targeted_change} | **Reason:** {log.reason} "
                f"| **Regressions:** {', '.join(log.regressions) or 'None'} "
                f"| **Decision:** `{log.decision}`"
            )

    remaining = [r for r in final_scorecard.results if not r.passed]
    lines.extend(["", "## 5. Remaining Failures & Likely Causes"])
    if not remaining:
        lines.append("- None. All evaluation cases passed all required checks.")
    else:
        for r in remaining:
            lines.append(
                f"- **{r.case_id}** (`{r.category}`, `{r.failure_category or 'prompt_defect'}`): "
                f"{r.question} — {r.judge_explanation}"
            )

    lines.extend(["", "## 6. Limitations & Unsupported Requests"])
    if requirements.unsupported_requests:
        for req in requirements.unsupported_requests:
            lines.append(f"- **Unsupported request:** {req}")
    else:
        lines.append("- No unsupported requests flagged.")

    if requirements.open_questions:
        for q in requirements.open_questions:
            lines.append(f"- **Open intake question:** {q}")

    return "\n".join(lines)


def build_artifacts_zip(
    requirements: RequirementsDocument,
    final_definition: AgentDefinition,
    eval_cases: list[EvalCase],
    final_scorecard: EvalScorecard,
    iteration_logs: list[IterationLog],
    report_md: str,
) -> bytes:
    """Package all run artifacts into an in-memory ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("requirements.json", json.dumps(requirements.to_dict(), indent=2))
        zf.writestr("agent_definition.json", json.dumps(final_definition.to_dict(), indent=2))
        zf.writestr("eval_cases.json", json.dumps([c.to_dict() for c in eval_cases], indent=2))
        zf.writestr("scorecard.json", json.dumps(final_scorecard.to_dict(), indent=2))
        zf.writestr("iteration_logs.json", json.dumps([l.to_dict() for l in iteration_logs], indent=2))
        zf.writestr("report.md", report_md)
    return buf.getvalue()
