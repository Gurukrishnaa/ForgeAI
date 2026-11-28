"""ForgeAI Streamlit application entrypoint."""

import json

import pandas as pd
import streamlit as st

from src.config import load_config
from src.document_processor import process_streamlit_uploads
from src.groundability import assess_groundability
from src.intake import build_requirements_document, generate_intake_questions
from src.llm import make_gemini_generator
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
        st.session_state.pop("intake_plan", None)
        st.session_state.pop("requirements_doc", None)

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
            st.session_state.pop("requirements_doc", None)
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


if __name__ == "__main__":
    main()
