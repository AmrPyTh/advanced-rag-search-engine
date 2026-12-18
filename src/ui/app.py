from __future__ import annotations

import streamlit as st

from src.ui.api_client import APIClient, FrontendAPIError
from src.ui.components import render_backend_status, render_evaluation_dashboard, render_query_result
from src.ui.config import FrontendConfig
from src.ui.evaluation import load_evaluation_dashboard
from src.ui.state import accept_submission, clear_query_state


EXAMPLE_QUESTIONS = (
    "What is multi-head attention?",
    "Why are dot products scaled by the square root of the key dimension?",
    "How does encoder-decoder attention work in the Transformer?",
)


def main() -> None:
    st.set_page_config(
        page_title="Advanced RAG Search Engine",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Advanced RAG Search Engine")
    st.caption(
        "A grounded question-answering system with configurable dense and hybrid retrieval, "
        "validated citations, abstention handling, and transparent evaluation evidence."
    )

    config = FrontendConfig.from_environment()
    mode = st.sidebar.selectbox(
        "Retrieval mode", options=("quality", "fast"), index=0,
        format_func=lambda value: "Quality Mode" if value == "quality" else "Fast Mode",
    )
    st.sidebar.caption("Quality uses dense + BM25 candidates and Cross-Encoder reranking. Fast uses dense retrieval.")

    if st.sidebar.button("Clear / reset", use_container_width=True):
        clear_query_state(st.session_state)
        st.rerun()
    st.sidebar.subheader("Example questions")
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        if st.sidebar.button(example, key=f"example_{index}", use_container_width=True):
            st.session_state["question_input"] = example
            st.session_state.pop("last_submission_signature", None)
            st.rerun()

    health = ready = info = None
    backend_error = None
    with APIClient(config) as client:
        try:
            health = client.health()
            ready = client.ready()
            info = client.info()
        except FrontendAPIError as exc:
            backend_error = exc.safe_message
        render_backend_status(health, ready, info, backend_error)

        query_tab, evaluation_tab = st.tabs(("Ask a question", "Evaluation dashboard"))
        with query_tab:
            with st.form("query_form", clear_on_submit=False):
                question = st.text_area(
                    "Question", key="question_input", height=120,
                    placeholder="Ask a question about the indexed Transformer paper…",
                    max_chars=2000,
                )
                submitted = st.form_submit_button(
                    "Generate Answer", type="primary", use_container_width=True,
                    disabled=ready is None,
                )
            if submitted and not question.strip():
                st.warning("Enter a non-empty question.")
            elif accept_submission(st.session_state, question, mode, submitted):
                st.session_state.pop("query_error", None)
                with st.spinner("Retrieving evidence and generating a grounded answer…"):
                    try:
                        st.session_state["query_result"] = client.query(question, mode)
                    except FrontendAPIError as exc:
                        st.session_state.pop("query_result", None)
                        st.session_state["query_error"] = exc.safe_message
            if st.session_state.get("query_error"):
                st.error(st.session_state["query_error"])
            if st.session_state.get("query_result"):
                render_query_result(st.session_state["query_result"])

        with evaluation_tab:
            try:
                render_evaluation_dashboard(load_evaluation_dashboard())
            except (OSError, ValueError) as exc:
                st.error("The frozen evaluation artifacts could not be loaded.")


if __name__ == "__main__":
    main()
