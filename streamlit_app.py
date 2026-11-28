"""ForgeAI Streamlit application entrypoint."""

import streamlit as st
from src.config import load_config

st.set_page_config(
    page_title="ForgeAI — The Agent That Builds Agents",
    page_icon="🛠️",
    layout="wide",
)


def main() -> None:
    """Render the Milestone 1 foundation page."""
    config = load_config()

    st.title("ForgeAI")
    st.subheader("The Agent That Builds Agents")
    st.write(
        "Upload a document folder and provide a one-paragraph brief to generate, "
        "evaluate, optimize, and chat with a grounded AI agent."
    )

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
    st.markdown("### Planned Pipeline Stages")
    stages = [
        "1. **Create Run** — Brief and document upload (PDF/CSV)",
        "2. **Intake** — Up to 5 clarifying questions",
        "3. **Requirements & Groundability** — Supported vs. unsupported topic check",
        "4. **Agent Generation** — Declarative definition + tool selection",
        "5. **Evaluation** — 20+ auto-generated cases + deterministic & LLM judge",
        "6. **Optimization** — Up to 3 targeted critic-optimizer iterations",
        "7. **Final Report** — Honest scorecard and downloadable artifacts",
        "8. **Chat** — Interactive chat using the same generic runtime",
    ]
    for stage in stages:
        st.markdown(f"- {stage}")


if __name__ == "__main__":
    main()
