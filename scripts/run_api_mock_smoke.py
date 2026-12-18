"""Run the Phase F API with a deterministic, network-free RAG service."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import uvicorn

from src.api.config import APISettings
from src.api.main import create_app
from src.generation.types import TokenUsage
from src.retrieval.types import RetrievalMode
from src.validation import FinalOutcomeStatus


class MockRAGService:
    def ask(self, question: str, mode: str):
        selected = RetrievalMode.parse(mode)
        citation = SimpleNamespace(
            source_id="S1", chunk_id="mock-chunk", document_id="mock-document",
            source_filename="Attention.pdf", page_number=3, retrieval_rank=1,
            retrieval_mode=selected.value,
        )
        outcome = SimpleNamespace(
            status=FinalOutcomeStatus.VALIDATED_ANSWER,
            reason_code="STRUCTURALLY_VALIDATED",
            answer="Synthetic grounded smoke-test answer.",
            insufficient_evidence=False,
            citations=(citation,),
            generation_attempted=True,
            abstention_origin=None,
            diagnostics=(),
        )
        return SimpleNamespace(
            final_outcome=outcome,
            retrieval_mode=selected,
            total_duration_ms=1.0,
            usage=TokenUsage(10, 5, None, 15),
            failure=None,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    settings = APISettings(app_name="Advanced RAG Search Engine — Synthetic UI Smoke")
    app = create_app(settings, service_factory=lambda _: MockRAGService())
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
