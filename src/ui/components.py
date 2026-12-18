from __future__ import annotations

from typing import Mapping

import pandas as pd
import streamlit as st


def render_backend_status(health: dict | None, ready: dict | None, info: dict | None, error: str | None) -> None:
    st.sidebar.subheader("Backend")
    if error:
        st.sidebar.error(error)
        return
    if health and ready:
        st.sidebar.success("API healthy and locally ready")
    if info:
        if "Synthetic UI Smoke" in str(info.get("name", "")):
            st.sidebar.warning("Synthetic offline demo backend — no retrieval or Gemini request.")
        st.sidebar.caption(f"Vector database: {info.get('vector_store_backend', 'unknown').title()}")
        st.sidebar.caption(f"Model: {info.get('model', 'unknown')}")
    st.sidebar.caption("Readiness does not verify live provider availability.")


def result_kind(result: Mapping) -> tuple[str, str]:
    outcome = result.get("outcome")
    insufficient = result.get("insufficient_evidence") is True
    answer = result.get("answer")
    if outcome == "validated_answer":
        return "success", "Validated answer"
    if outcome == "validated_abstention" and insufficient and isinstance(answer, str) and answer.strip():
        return "warning", "Partial answer / insufficient evidence"
    if outcome == "validated_abstention":
        return "info", "Validated abstention"
    return "error", "Unsupported response"


def render_query_result(result: Mapping) -> None:
    kind, label = result_kind(result)
    getattr(st, kind)(label)
    answer = result.get("answer")
    st.subheader("Answer")
    st.write(answer if isinstance(answer, str) and answer else "No answer was generated.")
    if result.get("insufficient_evidence") is True:
        st.warning("The response indicates insufficient evidence for a complete answer.")

    citations = result.get("citations") or []
    with st.expander(f"Source citations ({len(citations)})"):
        if not citations:
            st.caption("No citations were emitted for this response.")
        for index, item in enumerate(citations, start=1):
            st.markdown(f"**{index}. {item.get('source_id', 'Unknown source')}**")
            st.write({
                "file": item.get("source_filename"),
                "page": item.get("page_number"),
                "chunk_id": item.get("chunk_id"),
                "retrieval_rank": item.get("retrieval_rank"),
            })

    evidence = result.get("evidence") or []
    with st.expander(f"Retrieved evidence ({len(evidence)})"):
        if not evidence:
            st.caption("No resolved evidence metadata is available.")
        for index, item in enumerate(evidence, start=1):
            st.markdown(f"**Evidence {index}**")
            st.write({
                "source": item.get("source_id"),
                "file": item.get("source_filename"),
                "page": item.get("page_number"),
                "chunk_id": item.get("chunk_id"),
                "mode": item.get("retrieval_mode"),
            })

    left, right = st.columns(2)
    latency = result.get("end_to_end_latency_ms")
    left.metric("End-to-end latency", f"{float(latency):,.0f} ms" if latency is not None else "Not reported")
    usage = result.get("token_usage") or {}
    total = usage.get("total_tokens")
    right.metric("Total tokens", f"{int(total):,}" if total is not None else "Not reported")
    available = {key: value for key, value in usage.items() if value is not None}
    if available:
        st.caption("Provider usage: " + ", ".join(f"{key.replace('_', ' ')}: {value}" for key, value in available.items()))


def render_evaluation_dashboard(data: Mapping) -> None:
    retrieval = data["retrieval"]
    answer = data["answer"]
    st.header("Frozen evaluation dashboard")
    st.info(
        "These are historical evaluation artifacts. Retrieval metrics are SQLite-based and were not reproduced on Qdrant."
    )
    st.subheader("Retrieval evaluation")
    st.caption(f"{retrieval['question_count']} held-out questions from the same indexed document.")
    labels = {
        "precision_at_10": "Precision@10", "recall_at_10": "Recall@10", "mrr_at_10": "MRR@10",
    }
    columns = st.columns(3)
    for column, key in zip(columns, labels):
        baseline = retrieval["baseline"][key]
        optimized = retrieval["optimized"][key]
        relative = retrieval["relative_improvement"][key]
        column.metric(labels[key], f"{optimized:.2%}", f"{relative:.2%} relative vs {baseline:.2%}")
    chart = pd.DataFrame({
        "Baseline (Dense)": {labels[key]: retrieval["baseline"][key] for key in labels},
        "Optimized": {labels[key]: retrieval["optimized"][key] for key in labels},
    })
    st.bar_chart(chart)

    st.subheader("Answer generation evaluation")
    st.caption("Ten-question AI-assisted, source-based assessment; no independent human verification.")
    quality = answer["quality"]
    first = st.columns(3)
    first[0].metric("Answer correctness", f"{quality['answer_correctness']:.2%}")
    first[1].metric("Required-element completeness", f"{quality['answer_completeness']:.2%}")
    first[2].metric("Faithfulness", f"{quality['faithfulness_to_selected_context']:.2%}")
    second = st.columns(3)
    second[0].metric("Citation validity", f"{quality['citation_structural_validity']:.2%}")
    second[1].metric("False-abstention rate", f"{quality['false_abstention_rate']:.2%}")
    second[2].metric("Operational success", f"{quality['operational_success_rate']:.2%}")

    outcomes = answer["outcomes"]
    outcome_chart = pd.DataFrame({"Questions": {
        "Full answers": outcomes.get("full_answers", 0),
        "Partial answers": outcomes.get("partial_answers", 0),
        "Appropriate abstentions": outcomes.get("appropriate_abstentions", 0),
        "Inappropriate abstentions": outcomes.get("inappropriate_abstentions", 0),
        "Operational failures": outcomes.get("operational_failures", 0),
    }})
    st.bar_chart(outcome_chart)
    latency = answer["latency_ms"]
    latency_columns = st.columns(3)
    latency_columns[0].metric("Mean latency", f"{latency['mean']:,.1f} ms")
    latency_columns[1].metric("Median latency", f"{latency['median']:,.1f} ms")
    latency_columns[2].metric("P95 latency", f"{latency['p95']:,.1f} ms")
    st.warning(
        "Correctness includes correct partial answers. Abstention correctness used two unanswerable questions. "
        "This dashboard does not make a production-readiness claim."
    )
