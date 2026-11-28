"""ForgeAI Streamlit application entrypoint."""

import pandas as pd
import streamlit as st

from src.config import load_config
from src.document_processor import process_streamlit_uploads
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

    uploaded_files = st.file_uploader(
        "Upload Documents (PDF and CSV supported)",
        accept_multiple_files=True,
        help="Upload one or more PDF or CSV files. Unsupported or unreadable files are flagged in the inventory.",
    )

    if st.button("Process Documents", type="primary", disabled=not uploaded_files):
        ingestion = process_streamlit_uploads(uploaded_files)
        retriever = DocumentRetriever()
        retriever.index_chunks(ingestion.chunks)

        st.session_state["brief"] = brief
        st.session_state["ingestion_result"] = ingestion
        st.session_state["retriever"] = retriever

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
                st.text(chunk.text[:400])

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


if __name__ == "__main__":
    main()
