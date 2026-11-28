"""Reproducible end-to-end demo dataset generator and pipeline runner."""

import argparse
import json
from pathlib import Path

import pymupdf

from src.agent_generator import generate_agent_definition
from src.agent_runtime import AgentRuntime
from src.document_processor import process_uploaded_files
from src.eval_generator import generate_evaluation_set
from src.groundability import assess_groundability
from src.intake import build_requirements_document, generate_intake_questions
from src.judge import evaluate_agent
from src.llm import make_gemini_generator
from src.optimizer import MAX_OPTIMIZER_ITERATIONS, optimize_agent
from src.report import generate_honest_report
from src.retrieval import DocumentRetriever
from src.schemas import (
    AgentDefinition,
    EvalCase,
    IntakePlan,
    RequirementsDocument,
    TopicGroundability,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _write_pdf(path: Path, pages: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        rect = pymupdf.Rect(54, 54, 540, 740)
        page.insert_textbox(rect, page_text, fontsize=11, fontname="helv")
    doc.save(path)
    doc.close()


def ensure_demo_documents() -> None:
    """Create the synthetic PDFs for Demo A (HR) and Demo B (Procurement)."""
    hr_docs = ROOT_DIR / "data" / "hr_assistant" / "documents"
    _write_pdf(
        hr_docs / "leave_and_attendance_policy.pdf",
        [
            (
                "OCEANIC SHORE STAFF HR POLICY — LEAVE & ATTENDANCE (PAGE 1)\n\n"
                "1. Annual Leave Entitlement\n"
                "Full-time shore staff receive 20 working days of paid annual leave per calendar year, "
                "accrued monthly at 1.67 days per month. Up to 5 unused annual leave days may be carried "
                "over into Q1 (January–March) of the following year; any remaining unused days expire on March 31.\n\n"
                "2. Sick Leave\n"
                "Employees are entitled to 10 paid sick leave days per calendar year. A valid medical certificate "
                "is mandatory for any absence exceeding 3 consecutive working days."
            ),
            (
                "OCEANIC SHORE STAFF HR POLICY — LEAVE & ATTENDANCE (PAGE 2)\n\n"
                "3. Parental Leave\n"
                "Primary caregivers receive 16 weeks of paid parental leave. Secondary caregivers receive "
                "4 weeks of paid parental leave, to be taken within 6 months of birth or adoption.\n\n"
                "4. Working Hours & Hybrid Remote Work\n"
                "Core working hours for shore offices are 09:30 to 16:00 local time. Eligible shore staff "
                "may work remotely up to 2 days per week with prior written approval from their line manager."
            ),
        ],
    )

    _write_pdf(
        hr_docs / "benefits_and_expenses_policy.pdf",
        [
            (
                "OCEANIC SHORE STAFF HR POLICY — BENEFITS & EXPENSES (PAGE 1)\n\n"
                "1. Medical Insurance\n"
                "All permanent shore employees are covered under the Corporate Group Medical Plan, including "
                "spouse and up to 2 dependent children. In-network consultations and hospitalization carry a "
                "zero ($0) annual deductible.\n\n"
                "2. Learning & Training Allowance\n"
                "Each permanent employee is eligible for up to $1,500 USD per calendar year for job-related "
                "courses, certifications, or conferences with prior HR and manager approval."
            ),
            (
                "OCEANIC SHORE STAFF HR POLICY — BENEFITS & EXPENSES (PAGE 2)\n\n"
                "3. Business Travel & Expense Reimbursement\n"
                "Approved business travel uses economy-class airfare for flights under 6 hours. "
                "Meal per-diem is capped at $75 USD per travel day. All itemized receipts must be submitted "
                "via the expense portal within 14 calendar days of trip completion."
            ),
        ],
    )

    proc_docs = ROOT_DIR / "data" / "procurement_assistant" / "documents"
    _write_pdf(
        proc_docs / "supplier_guidelines.pdf",
        [
            (
                "FLEET SHIP-SPARES PROCUREMENT GUIDELINES (PAGE 1)\n\n"
                "1. Approved Supplier Tiers\n"
                "- SUP-NORDIC (Preferred Tier): Offers a 5% bulk discount on single purchase orders totaling "
                "$5,000 USD or more before discount.\n"
                "- SUP-PACIFIC (Standard Tier): Standard pricing with no bulk discount.\n"
                "- SUP-DELTA (Emergency Tier): Fast-track dispatch within 3-5 days; carries a flat $350 USD "
                "emergency air-freight surcharge per order.\n\n"
                "2. Unapproved Vendors\n"
                "Orders from vendors not listed in the approved supplier tiers above are strictly prohibited "
                "without an executive waiver."
            ),
            (
                "FLEET SHIP-SPARES PROCUREMENT GUIDELINES (PAGE 2)\n\n"
                "3. Purchase Approval Thresholds\n"
                "- Orders <= $2,500 USD: Approved by Fleet Superintendent.\n"
                "- Orders $2,501 to $15,000 USD: Require Fleet Manager approval.\n"
                "- Orders > $15,000 USD: Require Technical Director approval.\n\n"
                "4. Quality & Safety Compliance\n"
                "All critical safety spares (including steering, fire pump, and lifeboat components) require "
                "an ISO-9001 manufacturer certificate attached to the purchase order."
            ),
        ],
    )


def run_demo(demo_name: str, default_answers: dict[str, str] | None = None) -> Path:
    """Run the full ForgeAI pipeline on `data/<demo_name>` and save artifacts to `runs/<demo_name>`."""
    ensure_demo_documents()

    data_dir = ROOT_DIR / "data" / demo_name
    docs_dir = data_dir / "documents"
    run_dir = ROOT_DIR / "runs" / demo_name
    run_dir.mkdir(parents=True, exist_ok=True)

    brief = (data_dir / "brief.txt").read_text(encoding="utf-8").strip()
    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")

    file_pairs = [
        (p.name, p.read_bytes())
        for p in sorted(docs_dir.iterdir())
        if p.is_file() and p.name != ".gitkeep"
    ]
    ingestion = process_uploaded_files(file_pairs)
    retriever = DocumentRetriever()
    retriever.index_chunks(ingestion.chunks)

    generator = make_gemini_generator()

    intake_path = run_dir / "intake_questions.json"
    if intake_path.exists():
        print(f"[{demo_name}] 1/6 Reusing saved intake_questions.json...")
        raw_intake = json.loads(intake_path.read_text(encoding="utf-8"))
        intake_plan = IntakePlan(
            questions=raw_intake.get("questions", []),
            rationale=raw_intake.get("rationale", ""),
        )
    else:
        print(f"[{demo_name}] 1/6 Generating intake questions...")
        intake_plan = generate_intake_questions(brief, ingestion, generator=generator)
        intake_path.write_text(
            json.dumps({"questions": intake_plan.questions, "rationale": intake_plan.rationale}, indent=2),
            encoding="utf-8",
        )

    answers: dict[str, str] = {}
    if default_answers:
        for q in intake_plan.questions:
            answers[q] = default_answers.get(q, "Follow the uploaded documents strictly and cite sources.")
    else:
        for q in intake_plan.questions:
            answers[q] = "Follow the uploaded documents strictly, cite sources, and refuse unsupported requests."

    req_path = run_dir / "requirements.json"
    if req_path.exists():
        print(f"[{demo_name}] 2/6 Reusing saved requirements.json...")
        raw_req = json.loads(req_path.read_text(encoding="utf-8"))
        req = RequirementsDocument(
            brief=raw_req["brief"],
            audience=raw_req["audience"],
            scope=raw_req["scope"],
            tone=raw_req["tone"],
            must_answer_topics=raw_req.get("must_answer_topics", []),
            must_refuse_topics=raw_req.get("must_refuse_topics", []),
            unsupported_requests=raw_req.get("unsupported_requests", []),
            available_sources=raw_req.get("available_sources", []),
            required_tools=raw_req.get("required_tools", []),
            output_requirements=raw_req.get("output_requirements", []),
            clarifications=raw_req.get("clarifications", {}),
            open_questions=raw_req.get("open_questions", []),
            groundability=[TopicGroundability(**g) for g in raw_req.get("groundability", [])],
        )
    else:
        print(f"[{demo_name}] 2/6 Building requirements & checking groundability...")
        req = build_requirements_document(
            brief=brief,
            ingestion=ingestion,
            questions=intake_plan.questions,
            answers=answers,
            generator=generator,
        )
        req = assess_groundability(req, ingestion, retriever, generator=generator)
        req_path.write_text(json.dumps(req.to_dict(), indent=2), encoding="utf-8")

    defn_path = run_dir / "agent_definition.json"
    if defn_path.exists():
        print(f"[{demo_name}] 3/6 Reusing saved agent_definition.json...")
        defn = AgentDefinition.from_dict(json.loads(defn_path.read_text(encoding="utf-8")))
    else:
        print(f"[{demo_name}] 3/6 Generating agent definition...")
        defn = generate_agent_definition(req, ingestion, generator=generator)
        defn_path.write_text(json.dumps(defn.to_dict(), indent=2), encoding="utf-8")

    eval_cases_path = run_dir / "eval_cases.json"
    if eval_cases_path.exists():
        print(f"[{demo_name}] 4/6 Reusing saved eval_cases.json...")
        eval_cases = [EvalCase(**c) for c in json.loads(eval_cases_path.read_text(encoding="utf-8"))]
    else:
        print(f"[{demo_name}] 4/6 Generating 20+ evaluation cases...")
        eval_cases, eval_prompt = generate_evaluation_set(req, ingestion, min_cases=20, generator=generator)
        (run_dir / "eval_generation_prompt.txt").write_text(eval_prompt, encoding="utf-8")
        eval_cases_path.write_text(
            json.dumps([c.to_dict() for c in eval_cases], indent=2),
            encoding="utf-8",
        )

    print(f"[{demo_name}] 5/6 Running initial evaluation...")
    runtime = AgentRuntime(defn, retriever, ingestion=ingestion, generator=generator)
    initial_scorecard = evaluate_agent(runtime, eval_cases, judge_generator=generator)
    (run_dir / "initial_scorecard.json").write_text(
        json.dumps(initial_scorecard.to_dict(), indent=2),
        encoding="utf-8",
    )

    print(
        f"[{demo_name}] Initial score: {initial_scorecard.pass_rate}% "
        f"({initial_scorecard.passed_cases}/{initial_scorecard.total_cases})"
    )

    print(f"[{demo_name}] 6/6 Running targeted optimizer (max {MAX_OPTIMIZER_ITERATIONS} iterations)...")
    final_def, final_scorecard, logs = optimize_agent(
        definition=defn,
        initial_scorecard=initial_scorecard,
        cases=eval_cases,
        retriever=retriever,
        ingestion=ingestion,
        max_iterations=MAX_OPTIMIZER_ITERATIONS,
        optimizer_generator=generator,
        runtime_generator=generator,
        judge_generator=generator,
    )

    (run_dir / "agent_definition.json").write_text(
        json.dumps(final_def.to_dict(), indent=2),
        encoding="utf-8",
    )
    (run_dir / "iteration_logs.json").write_text(
        json.dumps([l.to_dict() for l in logs], indent=2),
        encoding="utf-8",
    )
    (run_dir / "final_scorecard.json").write_text(
        json.dumps(final_scorecard.to_dict(), indent=2),
        encoding="utf-8",
    )

    report_md = generate_honest_report(
        requirements=req,
        ingestion=ingestion,
        initial_scorecard=initial_scorecard,
        final_definition=final_def,
        final_scorecard=final_scorecard,
        iteration_logs=logs,
    )
    (run_dir / "report.md").write_text(report_md, encoding="utf-8")

    print(
        f"[{demo_name}] Final score: {final_scorecard.pass_rate}% "
        f"({final_scorecard.passed_cases}/{final_scorecard.total_cases}) | "
        f"Iterations: {len(logs)}"
    )
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ForgeAI end-to-end demo.")
    parser.add_argument("demo", choices=["hr_assistant", "procurement_assistant", "all"])
    args = parser.parse_args()

    if args.demo in ("hr_assistant", "all"):
        run_demo("hr_assistant")
    if args.demo in ("procurement_assistant", "all"):
        run_demo("procurement_assistant")
