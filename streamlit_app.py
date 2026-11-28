"""ForgeAI Streamlit application entrypoint."""

import json

import pandas as pd
import streamlit as st

from src.agent_generator import generate_agent_definition
from src.agent_runtime import AgentRuntime
from src.config import load_config
from src.document_processor import process_streamlit_uploads
from src.eval_generator import generate_evaluation_set
from src.groundability import assess_groundability
from src.intake import build_requirements_document, generate_intake_questions
from src.judge import evaluate_agent
from src.llm import make_gemini_generator
from src.optimizer import MAX_OPTIMIZER_ITERATIONS, run_optimization_iteration
from src.report import build_artifacts_zip, generate_honest_report
from src.retrieval import DocumentRetriever

st.set_page_config(
    page_title="ForgeAI — The Agent That Builds Agents",
    page_icon="🛠️",
    layout="wide",
)


def _render_sidebar() -> None:
    config = load_config()
    with st.sidebar:
        st.header("Environment Status")
        if config.gemini_api_key:
            st.success("Gemini API key: Configured")
        else:
            st.warning(
                "Gemini API key: Not configured. "
                "Add `GEMINI_API_KEY` to `.env` locally or Streamlit Secrets when deployed."
            )
        st.caption(f"Configured model: `{config.gemini_model}`")

        st.divider()
        st.subheader("Supported Formats")
        st.markdown("- **PDF** (`.pdf`) — page-level text extraction\n- **CSV** (`.csv`) — row-group extraction")


def _render_ingestion_stage() -> None:
    st.header("1. Create Run & Document Ingestion")

    brief = st.text_area(
        "Agent Brief",
        value=st.session_state.get("brief", ""),
        placeholder="Describe what the generated agent should do, who it serves, and any constraints...",
        height=110,
    )
    st.session_state["brief"] = brief

    uploaded_files = st.file_uploader(
        "Upload Documents (PDF and CSV supported)",
        accept_multiple_files=True,
        help="Upload one or more PDF or CSV files. Unsupported or unreadable files are flagged in the inventory.",
    )

    if st.button("Process Documents", type="primary", disabled=not uploaded_files):
        ingestion = process_streamlit_uploads(uploaded_files)
        retriever = DocumentRetriever()
        retriever.index_chunks(ingestion.chunks)

        st.session_state["ingestion_result"] = ingestion
        st.session_state["retriever"] = retriever
        for key in ("intake_plan", "requirements_doc", "agent_definition", "chat_history"):
            st.session_state.pop(key, None)

    ingestion = st.session_state.get("ingestion_result")
    if ingestion is None:
        return

    st.subheader("Document Inventory & Extraction Status")
    rows = []
    for item in ingestion.inventory:
        extent = (
            f"{item.pages} pages"
            if item.pages is not None
            else (f"{item.rows} rows" if item.rows is not None else "-")
        )
        rows.append(
            {
                "Filename": item.filename,
                "Type": item.file_type.upper(),
                "Status": item.status,
                "Size (bytes)": item.size_bytes,
                "Extent": extent,
                "Chunks": item.chunk_count,
                "Details": item.error or item.summary,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    processed_count = sum(1 for item in ingestion.inventory if item.status == "processed")
    st.caption(
        f"Processed {processed_count}/{len(ingestion.inventory)} files • "
        f"Total indexed chunks: {len(ingestion.chunks)}"
    )

    if ingestion.chunks:
        with st.expander("Preview Extracted Chunks", expanded=False):
            for chunk in ingestion.chunks[:5]:
                st.markdown(f"**{chunk.citation_label()}** (`{chunk.chunk_id}`)")
                st.write(chunk.text)

        st.subheader("Traceable Retrieval Check")
        query = st.text_input(
            "Test a query against the indexed chunks",
            placeholder="e.g., What is the annual leave policy? or part number...",
        )
        if query:
            retriever: DocumentRetriever = st.session_state["retriever"]
            hits = retriever.query(query, top_k=3)
            if not hits:
                st.info("No matching chunks found.")
            else:
                for hit in hits:
                    with st.container(border=True):
                        st.markdown(f"**Source:** `{hit.citation}` • **Score:** `{hit.score}`")
                        st.write(hit.chunk.text)


def _render_intake_and_requirements_stage() -> None:
    ingestion = st.session_state.get("ingestion_result")
    retriever = st.session_state.get("retriever")
    brief = (st.session_state.get("brief") or "").strip()

    if ingestion is None or retriever is None:
        return

    st.divider()
    st.header("2. Intake Interviewer (0–5 Questions)")

    if not brief:
        st.info("Enter an **Agent Brief** above to generate clarifying intake questions.")
        return

    if st.button("Generate Intake Questions"):
        try:
            with st.spinner("Inspecting brief and documents for ambiguities..."):
                generator = make_gemini_generator()
                plan = generate_intake_questions(brief, ingestion, generator=generator)
            st.session_state["intake_plan"] = plan
            for key in ("requirements_doc", "agent_definition", "chat_history"):
                st.session_state.pop(key, None)
        except Exception as exc:
            st.error(f"Intake generation failed: {exc}")

    plan = st.session_state.get("intake_plan")
    if plan is None:
        return

    if plan.rationale:
        st.caption(plan.rationale)

    answers: dict[str, str] = {}
    if not plan.questions:
        st.success("No clarifying questions needed — the brief and documents are clear.")
    else:
        for idx, question in enumerate(plan.questions, start=1):
            answers[question] = st.text_input(
                f"Q{idx}. {question}",
                key=f"intake_ans_{idx}",
                placeholder="Optional — leave blank to record as an open question",
            )

    st.divider()
    st.header("3. Structured Requirements & Groundability Guard")

    if st.button("Build & Verify Requirements", type="primary"):
        try:
            with st.spinner("Generating structured requirements and checking groundability..."):
                generator = make_gemini_generator()
                req = build_requirements_document(
                    brief=brief,
                    ingestion=ingestion,
                    questions=plan.questions,
                    answers=answers,
                    generator=generator,
                )
                req = assess_groundability(
                    requirements=req,
                    ingestion=ingestion,
                    retriever=retriever,
                    generator=generator,
                )
            st.session_state["requirements_doc"] = req
            for key in ("agent_definition", "chat_history"):
                st.session_state.pop(key, None)
        except Exception as exc:
            st.error(f"Requirements generation failed: {exc}")

    req = st.session_state.get("requirements_doc")
    if req is None:
        return

    col1, col2, col3 = st.columns(3)
    col1.markdown(f"**Audience:** {req.audience}")
    col2.markdown(f"**Tone:** {req.tone}")
    col3.markdown(f"**Selected Tools:** `{', '.join(req.required_tools) or 'None'}`")
    st.markdown(f"**Scope:** {req.scope}")

    if req.unsupported_requests:
        st.warning(
            "Unsupported requests flagged by Groundability Guard: "
            + ", ".join(req.unsupported_requests)
        )

    if req.groundability:
        st.subheader("Groundability Assessment")
        g_rows = [
            {
                "Topic": g.topic,
                "Status": g.status,
                "Evidence Sources": ", ".join(g.evidence_sources) or "-",
                "Reason": g.reason,
            }
            for g in req.groundability
        ]
        st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)

    with st.expander("View Requirements JSON", expanded=False):
        req_json = json.dumps(req.to_dict(), indent=2)
        st.code(req_json, language="json")
        st.download_button(
            "Download requirements.json",
            data=req_json,
            file_name="requirements.json",
            mime="application/json",
        )


def _render_agent_and_chat_stage() -> None:
    req = st.session_state.get("requirements_doc")
    ingestion = st.session_state.get("ingestion_result")
    retriever = st.session_state.get("retriever")
    if req is None or ingestion is None or retriever is None:
        return

    st.divider()
    st.header("4. Agent Generation")

    if st.button("Generate Agent Definition", type="primary"):
        try:
            with st.spinner("Generating declarative agent definition..."):
                generator = make_gemini_generator()
                defn = generate_agent_definition(req, ingestion, generator=generator)
            st.session_state["agent_definition"] = defn
            st.session_state["chat_history"] = []
        except Exception as exc:
            st.error(f"Agent generation failed: {exc}")

    defn = st.session_state.get("agent_definition")
    if defn is None:
        return

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Agent Name:** {defn.agent_name}")
    c2.markdown(f"**Tools:** `{', '.join(defn.tool_names) or 'None'}`")
    c3.markdown(f"**Top-K:** `{defn.retrieval.top_k}`")
    st.markdown(f"**Purpose:** {defn.purpose}")

    with st.expander("View Agent Definition JSON", expanded=False):
        defn_json = json.dumps(defn.to_dict(), indent=2)
        st.code(defn_json, language="json")
        st.download_button(
            "Download agent_definition.json",
            data=defn_json,
            file_name="agent_definition.json",
            mime="application/json",
        )

    st.divider()
    st.header("5. Evaluation Suite & Judge")

    if st.button("Generate Evaluation Set (20+ Cases)"):
        try:
            with st.spinner("Generating grounded evaluation cases..."):
                generator = make_gemini_generator()
                cases, eval_prompt = generate_evaluation_set(
                    req, ingestion, min_cases=20, generator=generator
                )
            st.session_state["eval_cases"] = cases
            st.session_state["eval_prompt"] = eval_prompt
            st.session_state.pop("eval_scorecard", None)
        except Exception as exc:
            st.error(f"Evaluation generation failed: {exc}")

    eval_cases = st.session_state.get("eval_cases")
    if eval_cases is not None:
        cat_counts: dict[str, int] = {}
        for c in eval_cases:
            cat_counts[c.category] = cat_counts.get(c.category, 0) + 1
        st.caption(
            f"Generated {len(eval_cases)} cases: "
            + ", ".join(f"{k}={v}" for k, v in sorted(cat_counts.items()))
        )

        if st.button("Run Evaluation", type="primary"):
            try:
                generator = make_gemini_generator()
                runtime = AgentRuntime(
                    definition=defn,
                    retriever=retriever,
                    ingestion=ingestion,
                    generator=generator,
                )
                with st.spinner("Running agent against evaluation set and scoring..."):
                    scorecard = evaluate_agent(runtime, eval_cases, judge_generator=generator)
                st.session_state["initial_scorecard"] = scorecard
                st.session_state["eval_scorecard"] = scorecard
                st.session_state["iteration_logs"] = []
            except Exception as exc:
                st.error(f"Evaluation run failed: {exc}")

    scorecard = st.session_state.get("eval_scorecard")
    if scorecard is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Cases", scorecard.total_cases)
        m2.metric("Passed", scorecard.passed_cases)
        m3.metric("Pass Rate", f"{scorecard.pass_rate}%")

        res_rows = [
            {
                "Case ID": r.case_id,
                "Category": r.category,
                "Passed": r.passed,
                "Grounded": r.grounded,
                "Facts OK": r.facts_correct,
                "Refusal OK": r.refusal_correct,
                "Failure": r.failure_category or "-",
                "Explanation": r.judge_explanation,
            }
            for r in scorecard.results
        ]
        st.dataframe(pd.DataFrame(res_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.header(f"6. Targeted Optimization (Max {MAX_OPTIMIZER_ITERATIONS} Iterations)")
        logs = st.session_state.setdefault("iteration_logs", [])
        can_iterate = len(logs) < MAX_OPTIMIZER_ITERATIONS and scorecard.passed_cases < scorecard.total_cases

        if st.button("Run Next Optimization Iteration", disabled=not can_iterate):
            try:
                generator = make_gemini_generator()
                next_iter = len(logs) + 1
                with st.spinner(f"Running optimization iteration {next_iter}/{MAX_OPTIMIZER_ITERATIONS}..."):
                    new_defn, new_scorecard, log = run_optimization_iteration(
                        definition=defn,
                        current_scorecard=scorecard,
                        cases=eval_cases,
                        retriever=retriever,
                        ingestion=ingestion,
                        iteration=next_iter,
                        optimizer_generator=generator,
                        runtime_generator=generator,
                        judge_generator=generator,
                    )
                logs.append(log)
                st.session_state["agent_definition"] = new_defn
                st.session_state["eval_scorecard"] = new_scorecard
                defn = new_defn
                scorecard = new_scorecard
                st.rerun()
            except Exception as exc:
                st.error(f"Optimization iteration failed: {exc}")

        if logs:
            log_rows = [
                {
                    "Iteration": l.iteration,
                    "Score Before": f"{l.score_before}%",
                    "Score After": f"{l.score_after}%",
                    "Targeted Change": l.targeted_change,
                    "Regressions": ", ".join(l.regressions) or "None",
                    "Decision": l.decision,
                }
                for l in logs
            ]
            st.dataframe(pd.DataFrame(log_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.header("7. Honest Final Report & Artifacts")
        initial_sc = st.session_state.get("initial_scorecard", scorecard)
        report_md = generate_honest_report(
            requirements=req,
            ingestion=ingestion,
            initial_scorecard=initial_sc,
            final_definition=defn,
            final_scorecard=scorecard,
            iteration_logs=logs,
        )
        with st.expander("View Honest Report", expanded=False):
            st.markdown(report_md)

        zip_bytes = build_artifacts_zip(
            requirements=req,
            final_definition=defn,
            eval_cases=eval_cases,
            final_scorecard=scorecard,
            iteration_logs=logs,
            report_md=report_md,
        )
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download report.md",
            data=report_md,
            file_name="report.md",
            mime="text/markdown",
        )
        d2.download_button(
            "Download All Artifacts (ZIP)",
            data=zip_bytes,
            file_name="forgeai_artifacts.zip",
            mime="application/zip",
        )

    st.divider()
    st.header("8. Chat with Generated Agent")
    history = st.session_state.setdefault("chat_history", [])
    for msg in history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("citations"):
                st.caption("Sources: " + ", ".join(msg["citations"]))

    user_prompt = st.chat_input("Ask the generated agent a question...")
    if user_prompt:
        history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.write(user_prompt)

        with st.chat_message("assistant"):
            try:
                runtime = AgentRuntime(
                    definition=defn,
                    retriever=retriever,
                    ingestion=ingestion,
                    generator=make_gemini_generator(),
                )
                with st.spinner("Thinking..."):
                    resp = runtime.ask(user_prompt, history=history[:-1])
                st.write(resp.answer)
                if resp.citations:
                    st.caption("Sources: " + ", ".join(resp.citations))
                if resp.tool_calls:
                    with st.expander("Tool Calls", expanded=False):
                        st.json(resp.tool_calls)
                history.append(
                    {
                        "role": "assistant",
                        "content": resp.answer,
                        "citations": resp.citations,
                    }
                )
            except Exception as exc:
                st.error(f"Agent runtime error: {exc}")


def main() -> None:
    """Render the ForgeAI application."""
    _render_sidebar()

    st.title("ForgeAI")
    st.subheader("The Agent That Builds Agents")
    st.write(
        "Upload a document folder and provide a one-paragraph brief to generate, "
        "evaluate, optimize, and chat with a grounded AI agent."
    )
    st.divider()
    _render_ingestion_stage()
    _render_intake_and_requirements_stage()
    _render_agent_and_chat_stage()


if __name__ == "__main__":
    main()
